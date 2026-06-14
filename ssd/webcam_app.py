# webcam_app.py

import cv2
import time

from face_detector import FaceDetector
from mask_classifier import MaskClassifier


def main():
    # Initialize models
    face_detector = FaceDetector(
        prototxt_path="models/deploy.prototxt",
        weights_path="models/res10_300x300_ssd_iter_140000.caffemodel",
        conf_threshold=0.5
    )

    mask_classifier = MaskClassifier(
        model_path="models/best_model.keras",
        img_size=96
    )

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Could not open webcam")
        return

    prev_time = 0

    print("🎥 Webcam started. Press 'q' to quit.")
   # print("Boxes sample:", boxes[:1])


    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Face detection
        boxes = face_detector.detect_faces(frame)
        print("Boxes sample:", boxes[:1])


        for (x1, y1, x2, y2, conf) in boxes:
            face = frame[y1:y2, x1:x2]

            if face.size == 0:
                continue

            label, confidence = mask_classifier.predict(face)

            color = (0, 255, 0) if label == "Mask" else (0, 0, 255)
            text = f"{label} ({confidence:.2f})"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                text,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

        # FPS calculation
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time else 0
        prev_time = curr_time

        cv2.putText(
            frame,
            f"FPS: {fps:.2f}",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2
        )

        cv2.imshow("Face Mask Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
