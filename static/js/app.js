// Cache to prevent layout thrashing
const cache = {
    pred: "",
    conf: "",
    sentence: "",
    top: ""
};

function updateState() {
    // Optimistic UI: Don't update if we are currently selecting
    if (window.isSelecting) return;

    fetch("/state")
        .then(res => res.json())
        .then(data => {
            // Pred Char
            const predChar = data.predicted_char || "-";
            if (cache.pred !== predChar) {
                document.getElementById("pred").innerText = predChar;
                cache.pred = predChar;
            }

            // Confidence
            const conf = Math.round(data.confidence * 100);
            const confStr = conf + "%";
            if (cache.conf !== confStr) {
                document.getElementById("conf").innerText = confStr;
                document.getElementById("confBar").style.width = confStr;
                cache.conf = confStr;
            }

            // Sentence
            const sentence = data.sentence;
            if (cache.sentence !== sentence) {
                document.getElementById("sentence").innerText = sentence;
                cache.sentence = sentence;
            }

            // Top Predictions (Only rebuild if changed)
            // Cheap check: join strings
            const currentTopStr = JSON.stringify(data.top_predictions);
            if (cache.top !== currentTopStr) {
                const top = document.getElementById("top");
                top.innerHTML = "";
                data.top_predictions.forEach(p => {
                    const li = document.createElement("li");
                    li.innerText = `${p[0]} (${Math.round(p[1] * 100)}%)`;
                    top.appendChild(li);
                });
                cache.top = currentTopStr;
            }

            // ---------------- LEARNING MODE LOGIC ----------------
            if (window.isLearningMode) {
                checkLearningAnswer(data.predicted_char);
            }
            // -----------------------------------------------------

            const sug = document.getElementById("suggestions");

            // Verify only updating if changed to prevent click loss
            const suggestionsStr = JSON.stringify(data.suggestions);
            if (sug.dataset.lastSuggestions !== suggestionsStr) {
                sug.dataset.lastSuggestions = suggestionsStr;
                sug.innerHTML = "";
                data.suggestions.forEach(w => {
                    const b = document.createElement("button");
                    b.className = "suggestion-badge m-1";
                    b.innerText = w;
                    b.onclick = () => {
                        // Optimistic UI Update
                        window.isSelecting = true;

                        // 1. Visual feedback
                        b.style.transform = "scale(0.95)";
                        b.style.opacity = "0.7";

                        // 2. Immediately clear suggestions from UI
                        sug.innerHTML = "";

                        // 3. Appending to sentence locally (optional, but good for feedback)
                        const sentenceSpan = document.getElementById("sentence");
                        sentenceSpan.innerText += w + " ";
                        cache.sentence = sentenceSpan.innerText; // Update cache to prevent flicker

                        fetch(`/select/${w}`).then(() => {
                            // Resume updates after a short delay to allow backend to process
                            setTimeout(() => {
                                window.isSelecting = false;
                                // Force immediate update
                                updateState();
                            }, 50);
                        }).catch(() => {
                            window.isSelecting = false;
                        });
                    };
                    sug.appendChild(b);
                });
            }
        }).catch(e => console.log("State fetch error (ignoring):", e));
}

function speak() { fetch("/speak"); }
function space() { fetch("/space"); }
function clearSentence() { fetch("/clear"); }


// ================= SPEECH TO SIGN LOGIC =================

let recognition = null;

function startSpeechToSign() {
    if (!('webkitSpeechRecognition' in window)) {
        alert("Speech recognition is not supported in this browser. Please use Chrome.");
        return;
    }

    // Show overlay immediately
    const overlay = document.getElementById('isl-overlay');
    const status = document.getElementById('isl-status');
    const wordDisplay = document.getElementById('isl-word-display');
    const gifDisplay = document.getElementById('isl-gif-display');

    overlay.classList.remove('d-none');
    status.innerText = "Listening...";
    wordDisplay.innerText = "";
    gifDisplay.style.display = 'none';

    recognition = new webkitSpeechRecognition();
    recognition.continuous = false;
    recognition.interimResults = false;
    recognition.lang = 'en-US';

    recognition.onresult = function (event) {
        const text = event.results[0][0].transcript;
        console.log("Recognized: ", text);
        status.innerText = "Processing: " + text;

        // Fetch GIFs from backend
        fetch('/process_speech', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text: text })
        })
            .then(res => res.json())
            .then(data => {
                playGifSequence(data.sequence);
            })
            .catch(err => {
                console.error(err);
                status.innerText = "Error processing request.";
            });
    };

    recognition.onerror = function (event) {
        console.error("Speech recognition error", event.error);
        status.innerText = "Error: " + event.error;
    };

    recognition.start();
}

function closeISLOverlay() {
    document.getElementById('isl-overlay').classList.add('d-none');
    if (recognition) {
        try { recognition.stop(); } catch (e) { }
    }
}

async function playGifSequence(sequence) {
    const gifDisplay = document.getElementById('isl-gif-display');
    const wordDisplay = document.getElementById('isl-word-display');
    const statusDisplay = document.getElementById('isl-status');

    statusDisplay.innerText = "Playing Sign Language...";
    gifDisplay.style.display = 'block';

    for (const item of sequence) {
        wordDisplay.innerText = item.word;

        if (item.type === 'gif') {
            gifDisplay.src = item.src;
            gifDisplay.style.display = 'block';
        } else {
            // Text only fallback (if GIF not found)
            gifDisplay.style.display = 'none';
        }

        // Duration: 2000ms per word
        await new Promise(r => setTimeout(r, 2000));
    }

    statusDisplay.innerText = "Finished";
    // Auto close after 2s
    setTimeout(closeISLOverlay, 2000);
}

// ================= LEARNING MODE START =================
window.isLearningMode = false;
let learningScore = 0;
let currentTarget = "A";
let lastMatchTime = 0;
const HOLD_DURATION = 1000; // ms to hold correct sign

function toggleLearningMode() {
    console.log("Toggle Learning Mode Clicked");
    window.isLearningMode = !window.isLearningMode;
    const signModeContainer = document.getElementById("mode-sign");
    const learnPanel = document.getElementById("learning-panel");
    const btnText = window.isLearningMode ? "Stop Practice" : "Practice Mode";

    // Update button text
    const btn = document.querySelector('.btn-learn');
    if (btn) btn.innerHTML = `<i class="fas fa-graduation-cap"></i> ${btnText}`;

    if (window.isLearningMode) {
        // Force switch to 'sign' mode first if not active
        if (signModeContainer && !signModeContainer.classList.contains('active')) {
            if (typeof switchMode === 'function') switchMode('sign');
        }

        if (signModeContainer) signModeContainer.classList.add('d-none'); // Hide the grid/video UI
        learnPanel.style.display = "flex";

        // Reset game
        learningScore = 0;
        updateScore();
        nextChallenge();
    } else {
        if (signModeContainer) signModeContainer.classList.remove('d-none'); // Restore grid
        learnPanel.style.display = "none";
    }
}

function nextChallenge() {
    const chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    currentTarget = chars[Math.floor(Math.random() * chars.length)];
    const targetEl = document.getElementById("target-letter");
    if (targetEl) targetEl.innerText = currentTarget;

    const feedback = document.getElementById("feedback-msg");
    if (feedback) feedback.innerText = "";

    const card = document.querySelector(".target-card");
    if (card) card.style.borderColor = "rgba(255,255,255,0.2)";
}

function updateScore() {
    const scoreEl = document.getElementById("score-display");
    if (scoreEl) scoreEl.innerText = learningScore;
}

function checkLearningAnswer(predictedChar) {
    if (!predictedChar) return;

    if (predictedChar === currentTarget) {
        const now = Date.now();
        if (now - lastMatchTime > 100) { // dragging/holding
            const card = document.querySelector(".target-card");
            if (card) card.style.borderColor = "#4ade80";

            if (!window.justScored) {
                triggerWin();
            }
        }
        lastMatchTime = now;
    } else {
        const card = document.querySelector(".target-card");
        if (card) card.style.borderColor = "rgba(255,255,255,0.2)";
    }
}

window.justScored = false;
function triggerWin() {
    window.justScored = true;
    learningScore += 10;
    updateScore();

    const feedback = document.getElementById("feedback-msg");
    if (feedback) {
        feedback.innerText = "Correct! 🎉";
        feedback.style.color = "#4ade80";
    }

    setTimeout(() => {
        nextChallenge();
        window.justScored = false;
    }, 1500);
}
// ================= LEARNING MODE END =================

// 6. Optimized Loop using RequestAnimationFrame
let lastUpdate = 0;
const UPDATE_INTERVAL = 50; // ms

function loop(timestamp) {
    if (timestamp - lastUpdate >= UPDATE_INTERVAL) {
        lastUpdate = timestamp;
        updateState();
    }
    requestAnimationFrame(loop);
}

// Start loop
requestAnimationFrame(loop);