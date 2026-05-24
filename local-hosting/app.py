import os
import time
from dataclasses import dataclass, field
from threading import Lock

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(__file__), ".cache", "matplotlib"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import cv2
import mediapipe as mp
import numpy as np
from flask import Flask, Response, jsonify, render_template, request


app = Flask(__name__, template_folder=".")

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


@dataclass
class TranslatorState:
    current_sign: str = "Waiting"
    stable_sign: str = ""
    sentence: str = ""
    confidence: float = 0.0
    frames_seen: int = 0
    last_committed: str = ""
    last_commit_time: float = 0.0
    history: list[str] = field(default_factory=list)


state = TranslatorState()
state_lock = Lock()

STABLE_FRAMES = 14
COMMIT_COOLDOWN_SECONDS = 1.0


def distance(a, b):
    return float(np.hypot(a.x - b.x, a.y - b.y))


def is_finger_up(landmarks, tip, pip, mcp):
    return landmarks[tip].y < landmarks[pip].y and landmarks[tip].y < landmarks[mcp].y


def thumb_is_open(landmarks, hand_label):
    thumb_tip = landmarks[4]
    thumb_ip = landmarks[3]
    if hand_label == "Right":
        return thumb_tip.x < thumb_ip.x
    return thumb_tip.x > thumb_ip.x


def detect_sign(hand_landmarks, hand_label):
    lm = hand_landmarks.landmark

    thumb_open = thumb_is_open(lm, hand_label)
    index_up = is_finger_up(lm, 8, 6, 5)
    middle_up = is_finger_up(lm, 12, 10, 9)
    ring_up = is_finger_up(lm, 16, 14, 13)
    pinky_up = is_finger_up(lm, 20, 18, 17)

    fingers = {
        "thumb": thumb_open,
        "index": index_up,
        "middle": middle_up,
        "ring": ring_up,
        "pinky": pinky_up,
    }

    thumb_index = distance(lm[4], lm[8])
    thumb_middle = distance(lm[4], lm[12])
    index_middle = distance(lm[8], lm[12])
    palm_width = max(distance(lm[5], lm[17]), 0.001)

    up_count = sum(fingers.values())
    sign = "Unknown"
    confidence = 0.45

    if up_count == 0:
        sign, confidence = "A", 0.86
    elif not thumb_open and index_up and middle_up and ring_up and pinky_up:
        sign, confidence = "B", 0.9
    elif thumb_index / palm_width < 0.65 and not index_up and not middle_up:
        sign, confidence = "C", 0.76
    elif thumb_open and index_up and not middle_up and not ring_up and not pinky_up:
        sign, confidence = "L", 0.91
    elif not thumb_open and index_up and middle_up and not ring_up and not pinky_up:
        sign, confidence = "V", 0.9
    elif not thumb_open and index_up and middle_up and ring_up and not pinky_up:
        sign, confidence = "W", 0.86
    elif thumb_open and not index_up and not middle_up and not ring_up and pinky_up:
        sign, confidence = "Y", 0.91
    elif not thumb_open and not index_up and not middle_up and not ring_up and pinky_up:
        sign, confidence = "I", 0.88
    elif thumb_index < 0.08 and thumb_middle < 0.14:
        sign, confidence = "O", 0.8
    elif thumb_open and index_up and middle_up and ring_up and pinky_up:
        sign, confidence = "SPACE", 0.85
    elif thumb_open and index_up and not middle_up and not ring_up and pinky_up:
        sign, confidence = "DELETE", 0.78

    return sign, confidence, fingers, index_middle


def commit_sign(sign):
    if sign == "Unknown" or sign == "Waiting":
        return

    now = time.time()
    if state.last_committed == sign and now - state.last_commit_time < COMMIT_COOLDOWN_SECONDS:
        return

    if sign == "SPACE":
        if state.sentence and not state.sentence.endswith(" "):
            state.sentence += " "
    elif sign == "DELETE":
        state.sentence = state.sentence[:-1]
    else:
        state.sentence += sign

    state.last_committed = sign
    state.last_commit_time = now
    state.history = (state.history + [sign])[-10:]


def update_translation(sign, confidence):
    with state_lock:
        state.current_sign = sign
        state.confidence = confidence

        if sign == state.stable_sign:
            state.frames_seen += 1
        else:
            state.stable_sign = sign
            state.frames_seen = 1

        if state.frames_seen >= STABLE_FRAMES:
            commit_sign(sign)
            state.frames_seen = 0


def draw_overlay(frame, sign, confidence, hand_label=None):
    height, width = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (width, 92), (14, 22, 33), -1)
    cv2.putText(
        frame,
        f"Sign: {sign}  Confidence: {confidence:.0%}",
        (18, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    if hand_label:
        cv2.putText(
            frame,
            f"Hand: {hand_label}",
            (18, 72),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (117, 220, 210),
            2,
            cv2.LINE_AA,
        )


def placeholder_frame(message):
    frame = np.zeros((480, 720, 3), dtype=np.uint8)
    frame[:] = (17, 24, 39)
    cv2.putText(frame, message, (40, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, "Check camera permission and restart.", (40, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (117, 220, 210), 2)
    return frame


def generate_frames():
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        frame = placeholder_frame("Camera not available")
        ok, buffer = cv2.imencode(".jpg", frame)
        if ok:
            while True:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
                time.sleep(1)
        return

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
    ) as hands:
        while True:
            success, frame = camera.read()
            if not success:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            sign = "Waiting"
            confidence = 0.0
            hand_label = None

            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                hand_label = results.multi_handedness[0].classification[0].label
                sign, confidence, _, _ = detect_sign(hand_landmarks, hand_label)
                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_draw.DrawingSpec(color=(117, 220, 210), thickness=2, circle_radius=2),
                    mp_draw.DrawingSpec(color=(246, 190, 118), thickness=2),
                )

            update_translation(sign, confidence)
            draw_overlay(frame, sign, confidence, hand_label)

            ok, buffer = cv2.imencode(".jpg", frame)
            if not ok:
                continue

            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"

    camera.release()


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/state")
def api_state():
    with state_lock:
        return jsonify(
            {
                "currentSign": state.current_sign,
                "sentence": state.sentence,
                "confidence": state.confidence,
                "history": state.history,
            }
        )


@app.route("/api/reset", methods=["POST"])
def api_reset():
    with state_lock:
        state.current_sign = "Waiting"
        state.stable_sign = ""
        state.sentence = ""
        state.confidence = 0.0
        state.frames_seen = 0
        state.last_committed = ""
        state.last_commit_time = 0.0
        state.history = []
    return jsonify({"ok": True})


@app.route("/api/append", methods=["POST"])
def api_append():
    data = request.get_json(silent=True) or {}
    text = str(data.get("text", ""))
    with state_lock:
        state.sentence += text
    return jsonify({"ok": True})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True, threaded=True)
