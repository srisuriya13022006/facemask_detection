from mask_classifier import MaskClassifier
import cv2

mc = MaskClassifier("models/best_model.keras")

img = cv2.imread(r"testimg\nm.jpg")
label, conf = mc.predict(img)

print(label, conf)
