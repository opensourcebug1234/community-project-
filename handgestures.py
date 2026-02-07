import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

def distance(p1, p2):
    return np.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

def detect_gesture(hand_landmarks, hand_label):
    lm = hand_landmarks.landmark

    thumb_tip = lm[4]
    index_tip = lm[8]
    middle_tip = lm[12]
    ring_tip = lm[16]
    pinky_tip = lm[20]

    index_mcp = lm[5]
    middle_mcp = lm[9]
    ring_mcp = lm[13]
    pinky_mcp = lm[17]
    thumb_ip = lm[3]

    index_up = index_tip.y < index_mcp.y
    middle_up = middle_tip.y < middle_mcp.y
    ring_up = ring_tip.y < ring_mcp.y
    pinky_up = pinky_tip.y < pinky_mcp.y

    # Thumb depends on left/right hand
    if hand_label == "Right":
        thumb_up = thumb_tip.x < thumb_ip.x
    else:
        thumb_up = thumb_tip.x > thumb_ip.x

    fingers_up = sum([thumb_up, index_up, middle_up, ring_up, pinky_up])

    thumb_index_dist = distance(thumb_tip, index_tip)

    if fingers_up == 0:
        return "Fist"
    elif fingers_up == 5:
        return "Open Hand"
    elif index_up and not middle_up and not ring_up and not pinky_up:
        return "One"
    elif index_up and middle_up and not ring_up and not pinky_up:
        return "Two / Peace"
    elif thumb_up and not index_up and not middle_up and not ring_up and not pinky_up:
        return "Thumbs Up"
    elif thumb_index_dist < 0.08 and middle_up and ring_up and pinky_up:
        return "OK"
    elif index_up and pinky_up and not middle_up and not ring_up:
        return "Rock On"
    else:
        return "Unknown"

def main():
    cap = cv2.VideoCapture(0)

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    )

    print("Hand Gesture Recognition started. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            for i, hand_landmarks in enumerate(results.multi_hand_landmarks):
                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                    mp_draw.DrawingSpec(color=(255, 0, 0), thickness=2)
                )

                hand_label = results.multi_handedness[i].classification[0].label
                gesture = detect_gesture(hand_landmarks, hand_label)

                cv2.putText(
                    frame,
                    f"{hand_label}: {gesture}",
                    (10, 40 + i * 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2
                )

        cv2.putText(frame, "Press 'q' to quit", (10, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow("Hand Gesture Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()

if __name__ == "__main__":
    main()