from inference import get_model
import cv2

# ADD YOUR API KEY
model = get_model(
    model_id="crowd-detection-rq6fw/1",
    api_key="jnUIckfGxK54gZQKarPF",
    #threshold=0.3
)
# Load image
image = cv2.imread("test.jpg")

# Run inference
results = model.infer(image,confidence=0.3)

# Draw predictions
for pred in results[0].predictions:
    x = int(pred.x)
    y = int(pred.y)
    w = int(pred.width)
    h = int(pred.height)

    x1 = int(x - w/2)
    y1 = int(y - h/2)
    x2 = int(x + w/2)
    y2 = int(y + h/2)

    cv2.rectangle(image, (x1, y1), (x2, y2), (0,255,0), 2)

# Show result
cv2.imshow("Detection Result", image)
cv2.waitKey(0)
cv2.destroyAllWindows()