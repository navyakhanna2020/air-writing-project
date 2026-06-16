import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

canvas = None
old_points = {"Left": (0, 0), "Right": (0, 0)}

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    
    # Initialize/resize canvas to match frame shape dynamically
    if canvas is None or canvas.shape != frame.shape:
        canvas = np.zeros_like(frame)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)
    
    if results.multi_hand_landmarks and results.multi_handedness:
        h, w, c = frame.shape

        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            mp_draw.draw_landmarks(frame, hand_landmarks,
                                   mp_hands.HAND_CONNECTIONS)

            lms = hand_landmarks.landmark
            hand_label = handedness.classification[0].label  # "Left" or "Right"

            index_tip = lms[8]
            tip_x = int(index_tip.x * w)
            tip_y = int(index_tip.y * h)

            for idx, lm in enumerate(lms):
                cx = int(lm.x * w)
                cy = int(lm.y * h)

                if idx == 8:
                    cv2.circle(frame, (cx, cy), 10, (255, 0, 255), -1)
                elif idx == 12:
                    cv2.circle(frame, (cx, cy), 10, (255, 0, 0), -1)
                elif idx == 4:
                    cv2.circle(frame, (cx, cy), 10, (0, 0, 255), -1)
                else:
                    cv2.circle(frame, (cx, cy), 5, (255, 255, 255), -1)

            index_up = lms[8].y < lms[6].y
            middle_up = lms[12].y < lms[10].y

            if index_up:
                old_x, old_y = old_points[hand_label]
                if old_x == 0 and old_y == 0:
                    old_x, old_y = tip_x, tip_y
                
                if middle_up:
                    # Eraser Mode: Index and Middle fingers both raised
                    # We draw black (0, 0, 0) with a larger brush size (e.g. 40)
                    cv2.line(canvas, (old_x, old_y), (tip_x, tip_y), (0, 0, 0), 40)
                    old_points[hand_label] = (tip_x, tip_y)
                    
                    # Draw visual eraser circle feedback on the live camera frame
                    cv2.circle(frame, (tip_x, tip_y), 20, (200, 200, 200), 2)
                else:
                    # Drawing Mode: Only Index finger raised
                    cv2.line(canvas, (old_x, old_y), (tip_x, tip_y), (255, 0, 255), 5)
                    old_points[hand_label] = (tip_x, tip_y)
                    
                    # Draw drawing cursor feedback on the live camera frame
                    cv2.circle(frame, (tip_x, tip_y), 5, (255, 0, 255), -1)
            else:
                # Reset tracking points if the index finger is lowered
                old_points[hand_label] = (0, 0)

            # Label hand dynamically near the wrist
            wrist = lms[0]
            wx, wy = int(wrist.x * w), int(wrist.y * h)
            color = (0, 255, 0) if hand_label == "Left" else (0, 0, 255)
            
            # Identify current hand state for user HUD
            if index_up and middle_up:
                state_str = "Eraser"
            elif index_up:
                state_str = "Drawing"
            else:
                state_str = "Idle"
                
            cv2.putText(frame, f"{hand_label} Hand ({state_str})", (wx - 40, wy - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Combine canvas drawing and original camera frame
    if canvas is not None:
        gray_canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray_canvas, 1, 255, cv2.THRESH_BINARY)
        frame[mask > 0] = canvas[mask > 0]
        
    cv2.imshow("Hand Tracking", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        if canvas is not None:
            canvas = np.zeros_like(frame)

cap.release()
cv2.destroyAllWindows()