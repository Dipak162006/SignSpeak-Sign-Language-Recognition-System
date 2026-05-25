import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
import json
import time
from collections import deque
import threading
import pyttsx3
from tensorflow.keras.layers import Dense, Dropout, LayerNormalization, MultiHeadAttention


# ================= TRANSFORMER BLOCK =================
class TransformerBlock(tf.keras.layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1):
        super().__init__()
        self.att = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads)
        self.ffn = tf.keras.Sequential([
            Dense(ff_dim, activation="relu"),
            Dense(embed_dim),
        ])
        self.layernorm1 = LayerNormalization(epsilon=1e-6)
        self.layernorm2 = LayerNormalization(epsilon=1e-6)
        self.dropout1 = Dropout(rate)
        self.dropout2 = Dropout(rate)

    def call(self, inputs, training=False):
        attn = self.att(inputs, inputs)
        attn = self.dropout1(attn, training=training)
        out1 = self.layernorm1(inputs + attn)
        ffn = self.ffn(out1)
        ffn = self.dropout2(ffn, training=training)
        return self.layernorm2(out1 + ffn)


# ================= ASL TRANSLATOR =================
class ASLTranslator:
    def __init__(self, model_path, class_mapping_path, confidence_threshold=0.7):

        # Load trained model
        self.model = tf.keras.models.load_model(
            model_path,
            custom_objects={"TransformerBlock": TransformerBlock},
            compile=False
        )

        # Load class mapping
        with open(class_mapping_path, "r") as f:
            self.class_to_idx = json.load(f)
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}

        # MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )

        # Load word list
        with open("data/word_list.txt", "r") as f:
            self.word_list = [w.strip().upper() for w in f if w.strip()]

        # Prediction state
        self.predicted_char = "-"
        self.prediction_confidence = 0.0
        self.top_predictions = []

        # Text buffers
        self.current_word = ""
        self.current_sentence = []
        self.suggestions = []

        # Timing & smoothing
        self.confidence_threshold = confidence_threshold
        self.last_commit_time = time.time()
        self.commit_delay = 0.8
        self.stability_buffer = deque(maxlen=7)

    # ================= FRAME PROCESSING =================
    def process_frame(self, frame):
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(image_rgb)

        if results.multi_hand_landmarks:
            hand = results.multi_hand_landmarks[0]

            mp.solutions.drawing_utils.draw_landmarks(
                frame, hand, self.mp_hands.HAND_CONNECTIONS
            )

            # Extract 21 * 3 = 63 landmarks
            landmarks = []
            for lm in hand.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])

            x = np.array(landmarks).reshape(1, 1, 63)
            preds = self.model.predict(x, verbose=0)[0]

            # Top 3 predictions
            idxs = np.argsort(preds)[-3:][::-1]
            self.top_predictions = [
                (self.idx_to_class[i], float(preds[i])) for i in idxs
            ]

            best_char, best_conf = self.top_predictions[0]

            if best_conf >= self.confidence_threshold:
                self.predicted_char = best_char
                self.prediction_confidence = best_conf

                # Add to smoothing buffer
                self.stability_buffer.append(best_char)

                # 🔥 ALWAYS update suggestions (REAL-TIME)
                self.update_suggestions()

                # Commit letter only after stability + delay
                if self.stability_buffer.count(best_char) >= 5:
                    if time.time() - self.last_commit_time > self.commit_delay:
                        self.current_word += best_char
                        self.last_commit_time = time.time()
                        self.stability_buffer.clear()

        return frame

    # ================= REAL-TIME SUGGESTIONS =================
    def update_suggestions(self):
        # Build prefix from committed word + live prediction (if exists)
        prefix = self.current_word

        if self.predicted_char and self.predicted_char != "-":
            prefix += self.predicted_char

        prefix = prefix.upper()

        # ❗ DO NOT clear suggestions automatically
        if len(prefix) == 0:
            return

        self.suggestions = [
            w for w in self.word_list
            if w.startswith(prefix)
        ][:5]


    # ================= ACTIONS =================
    def select_suggestion(self, word):
        self.current_word = word
        self.suggestions = []

    def add_space(self):
        if self.current_word:
            self.current_sentence.append(self.current_word)
            self.current_word = ""
        self.suggestions = []

    def clear_sentence(self):
        self.current_sentence = []
        self.current_word = ""
        self.predicted_char = "-"
        self.prediction_confidence = 0.0
        self.suggestions = []

    def speak_sentence(self):
        sentence = self.current_sentence.copy()
        if self.current_word:
            sentence.append(self.current_word)

        text = " ".join(sentence).strip()
        if not text:
            return

        def _speak():
            engine = pyttsx3.init()
            engine.say(text)
            engine.runAndWait()

        threading.Thread(target=_speak, daemon=True).start()

    # ================= FLASK STATE =================
    def get_state(self):
        sentence = self.current_sentence.copy()
        if self.current_word:
            sentence.append(self.current_word)

        return {
            "predicted_char": self.predicted_char,
            "confidence": float(self.prediction_confidence),
            "top_predictions": self.top_predictions,
            "sentence": " ".join(sentence),
            "suggestions": self.suggestions
        }