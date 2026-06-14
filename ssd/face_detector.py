import cv2
import numpy as np

class FaceDetector:
    def __init__(self, prototxt_path, weights_path, conf_threshold=0.5):
        """
        Load SSD face detector.
        """
        self.net = cv2.dnn.readNetFromCaffe(prototxt_path, weights_path)
        self.conf_threshold = conf_threshold

    def detect_faces(self, img):
        """
        Detect faces in a frame.
        Returns: list of bounding boxes [(x1, y1, x2, y2, confidence), ...]
        """
        (h, w) = img.shape[:2]

        # Prepare the image for the neural network
        blob = cv2.dnn.blobFromImage(
            img, 1.0, (300, 300),
            (104.0, 177.0, 123.0)
        )

        self.net.setInput(blob)
        detections = self.net.forward()

        boxes = []
        confidences = []

        # Iterate over the detections
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]

            if confidence > self.conf_threshold:
                # Compute coordinates and scale to image size
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (x1, y1, x2, y2) = box.astype("int")

                # Clamp coordinates to ensure they stay within image boundaries
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                # NMSBoxes expects [x, y, width, height]
                boxes.append([x1, y1, x2 - x1, y2 - y1])
                confidences.append(float(confidence))

        # Apply Non-Maximum Suppression (NMS) to reduce overlapping boxes
        idxs = cv2.dnn.NMSBoxes(
            boxes,
            confidences,
            self.conf_threshold,
            0.3  # NMS threshold
        )

        final_results = []

        if len(idxs) > 0:
            for i in idxs.flatten():
                x, y, w_box, h_box = boxes[i]
                conf = confidences[i]
                # Returning standard (x1, y1, x2, y2, confidence)
                final_results.append([x, y, x + w_box, y + h_box, conf])

        return final_results

# import cv2
# from inference import get_model


# class FaceDetector:
#     def __init__(self, api_key, conf_threshold=0.3):
#         """
#         Load Roboflow model for detection
#         """

#         self.conf_threshold = conf_threshold

#         # Load Roboflow model
#         self.model = get_model(
#             model_id="crowd-detection-rq6fw/1",
#             api_key=api_key
#         )

#     def detect_faces(self, img):
#         """
#         Detect objects in frame
#         Returns: [x1, y1, x2, y2, confidence]
#         """

#         results = self.model.infer(img, confidence=self.conf_threshold)

#         faces = []

#         for pred in results[0].predictions:

#             x = pred.x
#             y = pred.y
#             w = pred.width
#             h = pred.height
#             conf = float(pred.confidence)

#             x1 = int(x - w / 2)
#             y1 = int(y - h / 2)
#             x2 = int(x + w / 2)
#             y2 = int(y + h / 2)

#             faces.append([
#                 x1,
#                 y1,
#                 x2,
#                 y2,
#                 conf
#             ])

#         return faces