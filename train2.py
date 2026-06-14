import pandas as pd
import numpy as np
import cv2
import json
import os
import matplotlib.pyplot as plt
import random
import seaborn as sns
from keras import optimizers
from keras import backend as K
from keras.layers import Dense, Dropout, Activation, Flatten
from keras.layers import Conv2D, MaxPooling2D, BatchNormalization
from sklearn.model_selection import train_test_split
from keras.src.legacy.preprocessing.image import ImageDataGenerator
from keras.callbacks import ModelCheckpoint
from keras.callbacks import EarlyStopping
# File Pathsc
directory = r"face-mask-detection-dataset\versions\4\Medical mask\Medical mask\Medical Mask\annotations"
image_directory = r"face-mask-detection-dataset\versions\4\Medical mask\Medical mask\Medical Mask\images"

# Load Data
df = pd.read_csv(r"face-mask-detection-dataset\versions\4\train.csv")
df_test = pd.read_csv(r"face-mask-detection-dataset\versions\4\submission.csv")

# Load Caffe Model for Face Detection
cvNet = cv2.dnn.readNetFromCaffe('deploy.prototxt', 'weights.caffemodel')
def getJSON(filePathandName):
    with open(filePathandName, 'r') as f:
        return json.load(f)

def adjust_gamma(image, gamma=1.0):
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)])
    return cv2.LUT(image.astype(np.uint8), table.astype(np.uint8))

# Data Preprocessing
data = []
img_size = 96
mask = ['face_with_mask']
non_mask = ["face_no_mask"]
labels = {'mask': 0, 'without mask': 1}

for i in df["name"].unique():
    f = i + ".json"
    annotations = getJSON(os.path.join(directory, f)).get("Annotations")
    for j in annotations:
        if j["classname"] in mask or j["classname"] in non_mask:
            x, y, w, h = j["BoundingBox"]
            img = cv2.imread(os.path.join(image_directory, i), 1)
            # Crop to bounding box
            img = img[y:h, x:w]
            if img.size == 0: # Safety check for empty crops
                continue
            img = cv2.resize(img, (img_size, img_size))
            
            label = labels['mask'] if j["classname"] in mask else labels['without mask']
            data.append([img, label])

random.shuffle(data)

# Visualization of Class Distribution
p = ["Mask" if face[1] == 0 else "No Mask" for face in data]
sns.countplot(x=p)
plt.show()

# Prepare Features and Labels
X = []
Y = []
for features, label in data:
    X.append(features)
    Y.append(label)

X = np.array(X) / 255.0
X = X.reshape(-1, img_size, img_size, 3)
Y = np.array(Y)

# CNN Model Architecture
model = Sequential()
model.add(Conv2D(32, (3, 3), padding="same", activation='relu', input_shape=(img_size, img_size, 3)))
model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(Conv2D(128, (3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.25))

model.add(Flatten())
model.add(Dropout(0.5))
model.add(Dense(50, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(1, activation='sigmoid'))

model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

# Train-Test Split
xtrain, xval, ytrain, yval = train_test_split(X, Y, train_size=0.8, random_state=0)

# Data Augmentation
datagen = ImageDataGenerator(
    featurewise_center=False,
    samplewise_center=False,
    featurewise_std_normalization=False,
    samplewise_std_normalization=False,
    zca_whitening=False,
    rotation_range=10,
    width_shift_range=0.05,
    height_shift_range=0.05,
    horizontal_flip=True,
    vertical_flip=False
)
datagen.fit(xtrain)


checkpoint = ModelCheckpoint(
    'best_model.keras', 
    monitor='val_accuracy', 
    save_best_only=True, 
    mode='max'
)

early_stop=EarlyStopping(
    monitor='val_accuracy',
    patience=5,
    restore_best_weights=True
)
# Training
history = model.fit(
    datagen.flow(xtrain, ytrain, batch_size=32,shuffle=True),
    epochs=50,
    validation_data=(xval, yval),
    callbacks=[checkpoint,early_stop]
)


# Save Model
model.save("mask_detector_modele.h5")

# Inference and Visualization
test_images = ['1114.png', '1504.jpg', '0072.jpg', '0012.jpg', '0353.jpg', '1374.jpg']
gamma = 2.0
fig = plt.figure(figsize=(14, 14))
rows, cols = 3, 2
assign = {'0': 'Mask', '1': "No Mask"}

for j, im_name in enumerate(test_images):
    image = cv2.imread(os.path.join(image_directory, im_name), 1)
    if image is None: continue
    
    image = adjust_gamma(image, gamma=gamma)
    (h, w) = image.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(image, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
    
    cvNet.setInput(blob)
    detections = cvNet.forward()

    for i in range(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > 0.2:
            try:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (startX, startY, endX, endY) = box.astype("int")
                
                # Ensure coordinates are within image boundaries
                startX, startY = max(0, startX), max(0, startY)
                endX, endY = min(w, endX), min(h, endY)
                
                face_crop = image[startY:endY, startX:endX]
                face_crop = cv2.resize(face_crop, (img_size, img_size))
                face_crop = np.array(face_crop) / 255.0
                face_crop = face_crop.reshape(1, img_size, img_size, 3)
                
                result = model.predict(face_crop)
                label_Y = 1 if result > 0.5 else 0
                
                color = (0, 255, 0) if label_Y == 0 else (0, 0, 255)
                cv2.rectangle(image, (startX, startY), (endX, endY), color, 2)
                cv2.putText(image, assign[str(label_Y)], (startX, startY - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (36, 255, 12), 2)
            except Exception as e:
                pass

    ax = fig.add_subplot(rows, cols, j + 1)
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.axis('off')

plt.tight_layout()
plt.show()