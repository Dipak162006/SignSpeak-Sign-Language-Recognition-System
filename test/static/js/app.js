
// ================= SPEECH RECOGNITION (NEW) =================
let recognition = null;
let isListening = false;

// Cross-browser support
const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;

if (SpeechRecognition) {
    recognition = new SpeechRecognition();
    recognition.continuous = false;
    recognition.lang = 'en-US';
    recognition.interimResults = false;

    recognition.onstart = function() {
        console.log("Speech recognition started");
        isListening = true;
        const btn = document.getElementById("micBtn");
        if(btn) {
            btn.style.color = "#ef4444"; // Red to indicate recording
            btn.style.background = "rgba(239, 68, 68, 0.2)";
            btn.classList.add("pulse-animation");
        }
    };

    recognition.onend = function() {
        console.log("Speech recognition ended");
        isListening = false;
        const btn = document.getElementById("micBtn");
        if(btn) {
            btn.style.color = "white";
            btn.style.background = "";
            btn.classList.remove("pulse-animation");
        }
    };

    recognition.onresult = function(event) {
        const transcript = event.results[0][0].transcript;
        console.log("Speech recognized:", transcript);
        
        fetch("/add_speech", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text: transcript })
        })
        .then(res => res.json())
        .then(data => {
            console.log("Speech sent to backend", data);
            updateState(); // Force update
        })
        .catch(err => console.error("Error sending speech:", err));
    };

    recognition.onerror = function(event) {
        console.error("Speech recognition error", event.error);
        isListening = false;
        const btn = document.getElementById("micBtn");
        if(btn) {
            btn.style.color = "white"; // Reset color
            btn.style.background = "";
        }
        
        let msg = "Error occurred in speech recognition: " + event.error;
        if (event.error === 'not-allowed') {
            msg = "Microphone access denied. Please allow microphone permission.";
        } else if (event.error === 'no-speech') {
            msg = "No speech detected. Please try again.";
        }
        alert(msg);
    };
} else {
    console.warn("Speech Recognition API not supported in this browser.");
}

function toggleSpeech() {
    console.log("Toggle speech clicked"); // Debug
    if (!recognition) {
        alert("Speech recognition not supported in this browser. Please use Chrome, Edge, or Safari.");
        return;
    }
    if (isListening) {
        recognition.stop();
    } else {
        try {
            recognition.start();
        } catch (e) {
            console.error("Error starting recognition:", e);
            alert("Could not start microphone: " + e.message);
        }
    }
}

// ================= ORIGINAL LOGIC =================

// State update function
function updateState() {
    fetch('/state')
        .then(response => response.json())
        .then(data => {
            // Update predicted character
            const charElement = document.getElementById('predictedChar');
            if (charElement.textContent !== data.predicted_char) {
                charElement.style.animation = 'none';
                setTimeout(() => {
                    charElement.style.animation = 'scaleIn 0.5s ease';
                    charElement.textContent = data.predicted_char;
                }, 10);
            }

            // Update confidence
            const conf = Math.round(data.confidence * 100);
            document.getElementById('confidenceText').textContent = conf + '%';

            const circle = document.getElementById('confidenceCircle');
            if (circle) {
                const circumference = 283;
                const offset = circumference - (data.confidence * circumference);
                circle.style.strokeDashoffset = offset;
            }

            // Update top predictions
            const topPredContainer = document.getElementById('topPredictions');
            if (data.top_predictions && data.top_predictions.length > 0) {
                topPredContainer.innerHTML = data.top_predictions.map((pred, index) => {
                    const percentage = Math.round(pred[1] * 100);
                    let confClass = '';
                    if (percentage >= 80) confClass = 'conf-high';
                    else if (percentage >= 50) confClass = 'conf-mid';

                    // Enhanced UI Render
                    let barColor = '#3b82f6'; // Default Blue
                    if (percentage >= 80) barColor = '#10b981'; // Green
                    else if (percentage >= 50) barColor = '#06b6d4'; // Cyan
                    else if (percentage >= 30) barColor = '#f59e0b'; // Amber

                    return `
                    <div class="prediction-item">
                        <div class="pred-rank">${index + 1}</div>
                        <div class="pred-content">
                            <div class="pred-header">
                                <span class="pred-char">${pred[0]}</span>
                                <span class="pred-percent" style="color: ${barColor}">${percentage}%</span>
                            </div>
                            <div class="pred-bar-bg">
                                <div class="pred-bar-fill" style="width: ${percentage}%; background: ${barColor};"></div>
                            </div>
                        </div>
                    </div>
                `}).join('');
            } else {
                topPredContainer.innerHTML = '<div class="empty-state">Waiting for predictions...</div>';
            }

            // Update suggestions
            const suggestionsContainer = document.getElementById('suggestions');
            if (data.suggestions && data.suggestions.length > 0) {
                suggestionsContainer.innerHTML = data.suggestions.map(word =>
                    `<button class="suggestion-badge" onclick="selectSuggestion('${word}')">${word}</button>`
                ).join('');
            } else {
                suggestionsContainer.innerHTML = '<div class="empty-state">No suggestions yet</div>';
            }

            // Update buffer
            document.getElementById('buffer').textContent = data.current_buffer || '-';

            // Update sentence
            const sentenceElem = document.getElementById('sentence');
            if (sentenceElem.textContent !== data.sentence) {
                sentenceElem.textContent = data.sentence;
                translateText();
            }

            // Update FPS
            if (data.fps) {
                document.getElementById('fpsCounter').textContent = `FPS: ${data.fps}`;
            }

            // Handle Smart Actions
            if (data.action) {
                handleAction(data.action);
            }
        })
        .catch(error => console.error('Error updating state:', error));
}

function handleAction(action) {
    const overlay = document.getElementById('actionOverlay');
    const icon = document.getElementById('actionIcon');
    const text = document.getElementById('actionText');

    let message = "";
    let iconClass = "";

    if (action === "TIME") {
        const now = new Date();
        message = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
        iconClass = "fas fa-clock";
        speakText(`The time is ${message}`);
    }
    else if (action === "DATE") {
        const now = new Date();
        message = now.toLocaleDateString();
        iconClass = "fas fa-calendar-alt";
        speakText(`Today is ${message}`);
    }
    else if (action === "THEME") {
        message = "THEME SWITCHED";
        iconClass = "fas fa-adjust";
        document.body.classList.toggle('light-mode');
        speakText("Theme toggled");
    }

    // Show Overlay
    text.innerText = message;
    icon.className = `action-icon ${iconClass}`;
    overlay.classList.add('active');

    // Hide after 2 seconds
    setTimeout(() => {
        overlay.classList.remove('active');
    }, 2000);
}

function speakText(text) {
    const utterance = new SpeechSynthesisUtterance(text);
    window.speechSynthesis.speak(utterance);
}

function speakTranslation() {
    const text = document.getElementById('translationDisplay').innerText;
    if (!text || text === "Select language to translate...") return;

    const lang = document.getElementById('languageSelect').value;
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = lang; // Set the language
    window.speechSynthesis.speak(utterance);
}

// Control functions
function speak() {
    fetch('/speak')
        .then(response => response.json())
        .catch(error => console.error('Error speaking:', error));
}

function addSpace() {
    fetch('/space')
        .then(response => response.json())
        .then(() => updateState())
        .catch(error => console.error('Error adding space:', error));
}

function clearSentence() {
    fetch('/clear')
        .then(response => response.json())
        .then(() => updateState())
        .catch(error => console.error('Error clearing sentence:', error));
}

function backspace() {
    fetch('/backspace')
        .then(response => response.json())
        .then(() => updateState())
        .catch(error => console.error('Error backspacing:', error));
}

function selectSuggestion(word) {
    fetch(`/select/${word}`)
        .then(response => response.json())
        .then(() => updateState())
        .catch(error => console.error('Error selecting suggestion:', error));
}

function stopCamera() {
    fetch('/stop_camera')
        .then(response => response.json())
        .then(() => {
            document.getElementById('videoFeed').src = "";
            document.getElementById('cameraPlaceholder').style.display = "flex";
        });
}

function startCamera() {
    fetch('/start_camera')
        .then(response => response.json())
        .then(() => {
            document.getElementById('cameraPlaceholder').style.display = "none";
            // Add timestamp to prevent caching
            document.getElementById('videoFeed').src = "/video_feed?" + new Date().getTime();
        });
}

let lastSourceText = "";
let lastTargetLang = "";

function translateText() {
    const text = document.getElementById('sentence').textContent.trim();
    const lang = document.getElementById('languageSelect').value;

    if (!text) {
        document.getElementById('translationDisplay').textContent = "";
        return;
    }

    // Simple cache check
    if (text === lastSourceText && lang === lastTargetLang) return;

    fetch('/translate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: text, target: lang })
    })
        .then(res => res.json())
        .then(data => {
            if (data.translated_text !== undefined) {
                document.getElementById('translationDisplay').textContent = data.translated_text;
                lastSourceText = text;
                lastTargetLang = lang;
            }
        })
        .catch(err => console.error(err));
}

// ================= SIGN PLAYBACK =================

function playSigns() {
    const sentence = document.getElementById("sentence").innerText;
    if (!sentence) {
        alert("No sentence to sign!");
        return;
    }

    const modal = document.getElementById("signModal");
    modal.style.display = "flex";
    
    // Clean text: digits, spaces, letters
    const tokens = sentence.toUpperCase().split('').filter(c => /[A-Z0-9 ]/.test(c));
    if (tokens.length === 0) return;

    let i = 0;
    const speed = 800; // ms per sign

    const wordElem = document.getElementById("signWord");
    const imgElem = document.getElementById("signImage");
    const charElem = document.getElementById("signChar");
    const progressElem = document.getElementById("signProgress");

    wordElem.innerText = sentence;
    progressElem.style.width = "0%";

    function showNext() {
        if (i >= tokens.length) {
            setTimeout(closeSignModal, 1000);
            return;
        }

        const char = tokens[i];
        
        // Update Progress
        const pct = ((i + 1) / tokens.length) * 100;
        progressElem.style.width = pct + "%";

        if (char === ' ') {
            // Show blank/space
            imgElem.src = ""; 
            imgElem.style.display = "none";
            charElem.innerText = "SPACE";
            setTimeout(() => {
                i++;
                showNext();
            }, speed);
        } else {
            imgElem.style.display = "block";
            // Check if it's a number or letter. Assuming we only have letters A-Z for now.
            // If number, we might need a mapping or just skip/show text.
            // For now, try fetching image.
            
            imgElem.src = `/sign_image/${char}`;
            charElem.innerText = char;
            
            imgElem.onerror = () => {
                imgElem.style.display = "none"; // Hide broken image
            };
            
            setTimeout(() => {
                i++;
                showNext();
            }, speed);
        }
    }

    showNext();
}

function closeSignModal() {
    const modal = document.getElementById("signModal");
    modal.style.display = "none";
}

// Update state every 200ms
setInterval(updateState, 200);

// Initial state update
updateState();