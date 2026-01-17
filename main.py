import cv2
import numpy as np
import mediapipe as mp


# Configuration
LIGHT_DIR = np.array([-1, -1])  # Light from top-right → bottom-left
LIGHT_DIR = LIGHT_DIR / np.linalg.norm(LIGHT_DIR)

SHADOW_AREA_THRESH = 800
Z_DIST_THRESH = 2.0  # cm
ALIGN_DOT_THRESH = 0.7
ALIGN_RATIO_THRESH = 0.3


# Initialize MediaPipe
mp_face = mp.solutions.face_detection
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

face_detector = mp_face.FaceDetection(
    model_selection=0,
    min_detection_confidence=0.6
)

hand_detector = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)


# Camera
cap = cv2.VideoCapture(0)
cv2.namedWindow("Shadow Detection Phase", cv2.WINDOW_NORMAL)
cv2.namedWindow("Shadow Intensity Heatmap", cv2.WINDOW_NORMAL)


# Main Loop
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    face_results = face_detector.process(rgb)
    hand_results = hand_detector.process(rgb)

    hand_center = None
    heatmap = None


    # Hand Processing
    if hand_results.multi_hand_landmarks:
        for hand_landmarks in hand_results.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
            )

            hx = [lm.x for lm in hand_landmarks.landmark]
            hy = [lm.y for lm in hand_landmarks.landmark]
            hand_center = np.array([
                np.mean(hx) * w,
                np.mean(hy) * h
            ])

            cv2.circle(
                frame,
                tuple(hand_center.astype(int)),
                6,
                (255, 0, 0),
                -1
            )


    # Face Processing
    if face_results.detections:
        for det in face_results.detections:
            bbox = det.location_data.relative_bounding_box

            x1 = max(0, int(bbox.xmin * w))
            y1 = max(0, int(bbox.ymin * h))
            x2 = min(w, int((bbox.xmin + bbox.width) * w))
            y2 = min(h, int((bbox.ymin + bbox.height) * h))

            face_roi = frame[y1:y2, x1:x2]
            if face_roi.size == 0:
                continue

            # Shadow Extraction

            gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray, (7, 7), 0)

            shadow_mask = cv2.adaptiveThreshold(
                blur,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV,
                11,
                3
            )

            baseline = np.mean(blur)
            diff = np.clip(baseline - blur, 0, 255)
            diff = np.power(diff / 255.0, 0.5) * 255
            intensity = (diff * (shadow_mask / 255.0)).astype("uint8")
            intensity = cv2.normalize(intensity, None, 0, 255, cv2.NORM_MINMAX)

            heatmap = cv2.applyColorMap(intensity, cv2.COLORMAP_JET)
            overlay = cv2.addWeighted(face_roi, 0.6, heatmap, 0.4, 0)
            frame[y1:y2, x1:x2] = overlay


            # Shadow Metrics
            _, binary_shadow = cv2.threshold(intensity, 50, 255, cv2.THRESH_BINARY)
            shadow_area = np.sum(binary_shadow > 0)

            if shadow_area > 0:
                mean_loss = np.mean(intensity[binary_shadow > 0])
            else:
                mean_loss = 1.0

            k = 10000
            z_distance = k / (shadow_area * mean_loss)
            z_distance = np.clip(z_distance, 0, 50)


            # Shadow–Hand Coupling (CORE FIX)
            shadow_aligned = False
            shadow_points = np.column_stack(np.where(binary_shadow > 0))

            if hand_center is not None and len(shadow_points) > 50:
                shadow_points[:, 0] += y1
                shadow_points[:, 1] += x1

                vectors = shadow_points - hand_center
                norms = np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-6
                vectors = vectors / norms

                dots = np.dot(vectors, LIGHT_DIR)

                if np.mean(dots > ALIGN_DOT_THRESH) > ALIGN_RATIO_THRESH:
                    shadow_aligned = True

            # Final Decision
            if shadow_aligned and shadow_area > SHADOW_AREA_THRESH and z_distance < Z_DIST_THRESH:
                action = "Touching Face / Eating"
                color = (0, 0, 255)
            else:
                action = "No Action"
                color = (0, 255, 0)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                f"Z: {z_distance:.1f} cm | {action}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

    # Display
    cv2.imshow("Shadow Detection Phase", frame)
    if heatmap is not None:
        cv2.imshow("Shadow Intensity Heatmap", heatmap)

    key = cv2.waitKey(1)
    if key == 27 or key == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()