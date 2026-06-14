# mask_classifier.py

import cv2
import numpy as np
from keras.models import load_model


class   MaskClassifier:
    def __init__(self, model_path, img_size=96):
        """
        Load trained CNN mask classifier.
        """
        self.model = load_model(model_path)
        self.img_size = img_size

    def preprocess(self, face_img):
        """
        Preprocess face image for CNN.
        """
        face_img = cv2.resize(face_img, (self.img_size, self.img_size))
        face_img = face_img.astype("float32") / 255.0
        face_img = np.expand_dims(face_img, axis=0)
        return face_img

    def predict(self, face_img):
        """
        Predict mask / no-mask.
        Returns: (label, confidence)
        """
        face_input = self.preprocess(face_img)

        prob = self.model.predict(face_input, verbose=0)[0][0]

        if prob < 0.5:
            return "Mask", 1 - prob
        else:
            return "No Mask", prob
