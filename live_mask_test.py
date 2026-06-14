import cv2
import numpy as np
from keras.models import load_model

IMG_SIZE = 96
model = load_model("best_model.keras")

img = cv2.imread("mask2.jpg")
img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
img = img / 255.0
img = img.reshape(1, IMG_SIZE, IMG_SIZE, 3)

pred = model.predict(img)
print("Prediction:", pred)

if pred > 0.3:
    print("No Mask")
else:
    print("Mask")
