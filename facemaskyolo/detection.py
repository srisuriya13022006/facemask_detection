from inference_sdk import InferenceHTTPClient
import cv2
import datetime
import tempfile
import os

# Initialize client
CLIENT = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key="jnUIckfGxK54gZQKarPF"
)

# Label mapping (Vietnamese → English)
label_map = {
    "ko đeo khẩu trang": "no mask",
    "không đeo khẩu trang": "no mask",
    "ko deo khau trang": "no mask",
    "khong deo khau trang": "no mask",
    "deo khau trang": "mask",
    "đeo khẩu trang": "mask"
}

MODEL_ID = "facemask-detection-nyuzn/4"
WINDOW_TITLE = "YOLO Face Mask Detection"


def normalize_label(label_raw):
    if label_raw is None:
        return "unknown"
    return label_map.get(label_raw.strip().lower(), label_raw.strip().lower())


def get_color(label):
    if label == "mask":
        return (0, 255, 0)
    if label == "no mask":
        return (0, 0, 255)
    return (255, 255, 0)


def draw_header(image):
    header_text = "YOLO - Face Mask Detection"
    x, y = 20, 40
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.8
    thickness = 2

    (text_w, text_h), _ = cv2.getTextSize(header_text, font, font_scale, thickness)
    cv2.rectangle(image, (x - 10, y - text_h - 10), (x + text_w + 10, y + 10), (0, 0, 0), -1)
    cv2.putText(image, header_text, (x, y), font, font_scale, (255, 255, 255), thickness)


def draw_predictions(image, predictions):
    for pred in predictions:
        x = int(pred["x"])
        y = int(pred["y"])
        w = int(pred["width"])
        h = int(pred["height"])
        conf = float(pred.get("confidence", 0.0))
        label_raw = pred.get("class", "unknown")
        label = normalize_label(label_raw)
        color = get_color(label)

        x1 = int(x - w / 2)
        y1 = int(y - h / 2)
        x2 = int(x + w / 2)
        y2 = int(y + h / 2)

        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        text = f"{label} ({conf:.2f})"
        cv2.putText(image, text, (x1, max(y1 - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def infer_image_file(image_path):
    return CLIENT.infer(image_path, model_id=MODEL_ID)


def infer_frame(frame):
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp_path = tmp.name
        success, encoded = cv2.imencode('.jpg', frame)
        if not success:
            raise RuntimeError("Could not encode frame for inference")
        tmp.write(encoded.tobytes())

    try:
        result = CLIENT.infer(tmp_path, model_id=MODEL_ID)
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
    return result


def run_image_mode(input_path="image.png", output_path="output.jpg"):
    result = infer_image_file(input_path)
    image = cv2.imread(input_path)
    if image is None:
        print(f"❌ Could not load image: {input_path}")
        return

    draw_header(image)
    draw_predictions(image, result.get("predictions", []))
    cv2.imwrite(output_path, image)
    print(f"✅ Saved result to {output_path}")


def run_webcam_mode(camera_index=0):
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("❌ Could not open webcam")
        return

    print("🎥 Webcam started. Press 'q' to quit.")
    prev_time = None

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to read frame from webcam")
            break

        result = infer_frame(frame)
        draw_header(frame)
        draw_predictions(frame, result.get("predictions", []))

        curr_time = datetime.datetime.now().timestamp()
        fps = 1.0 / (curr_time - prev_time) if prev_time else 0.0
        prev_time = curr_time

        cv2.putText(frame, f"FPS: {fps:.2f}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        cv2.imshow(WINDOW_TITLE, frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="YOLO Face Mask Detection")
    parser.add_argument("--webcam", action="store_true", help="Run live webcam detection")
    parser.add_argument("--image", default="image.png", help="Input image path for single image detection")
    parser.add_argument("--output", default="output.jpg", help="Output image path for single image detection")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index")
    args = parser.parse_args()

    if args.webcam:
        run_webcam_mode(camera_index=args.camera)
    else:
        run_image_mode(input_path=args.image, output_path=args.output)
