import cv2
from face_detector import FaceDetector
from mask_classifier import MaskClassifier

# -------------------------
# Load models
# -------------------------

API_KEY = "jnUIckfGxK54gZQKarPF"
MASK_MODEL_PATH = "models/best_model.keras"
detector = FaceDetector(api_key=API_KEY)
classifier = MaskClassifier(MASK_MODEL_PATH)

# -------------------------
# Load image
# -------------------------

image = cv2.imread("test.jpg")

faces = detector.detect_faces(image)

# -------------------------
# Process each detected face
# -------------------------

for (x1, y1, x2, y2, conf) in faces:

    face = image[y1:y2, x1:x2]

    if face.size == 0:
        continue

    label, prob = classifier.predict(face)

    # choose color
    if label == "Mask":
        color = (0, 255, 0)
    else:
        color = (0, 0, 255)

    text = f"{label} {prob:.2f}"

    # draw bounding box
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

    # draw label
    cv2.putText(
        image,
        text,
        (x1, y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2
    )

# -------------------------
# Show result
# -------------------------

cv2.imshow("Mask Detection", image)
cv2.waitKey(0)
cv2.destroyAllWindows()