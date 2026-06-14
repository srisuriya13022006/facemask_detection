import cv2
import os
import urllib.request
from ultralytics import YOLO


class FaceDetector:
    def __init__(self, conf_threshold=0.4):
        """
        Load YOLOv8 face detector (auto download model)
        """

        self.conf_threshold = conf_threshold
        model_path = "yolov8s-face.pt"

        # Auto download if not present
        if not os.path.exists(model_path):
            print("Downloading YOLOv8 face model...")
            url = "https://github.com/andrisan/yolov8-face/releases/download/v1.0/yolov8s-face.pt"
            urllib.request.urlretrieve(url, model_path)

        self.model = YOLO(model_path)

    def detect_faces(self, img):
        """
        Detect faces in frame
        Returns: [x1, y1, x2, y2, confidence]
        """

        results = self.model(img, conf=self.conf_threshold)

        faces = []

        for r in results:
            if r.boxes is None:
                continue

            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])

                faces.append([
                    int(x1),
                    int(y1),
                    int(x2),
                    int(y2),
                    conf
                ])

        return faces
if __name__ == "__main__":

    detector = FaceDetector()

    img = cv2.imread("test.jpg")   # put an image in the same folder

    faces = detector.detect_faces(img)

    print("Faces detected:", len(faces))

    for (x1, y1, x2, y2, conf) in faces:
        cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)

    cv2.imshow("Faces", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()