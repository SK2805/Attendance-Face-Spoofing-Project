import os
import cv2
import numpy as np
import random
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from keras.utils import to_categorical, img_to_array
from sklearn.preprocessing import LabelEncoder
import pickle
from sklearn.model_selection import train_test_split

REAL_DIR = "sample_liveness_data/real"
FAKE_DIR = "sample_liveness_data/fake"

IMG_SIZE = 32

# ---------------- AUGMENTATIONS -------------------

def adjust_brightness(img):
    factor = random.uniform(0.4, 1.6)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv[:,:,2] = np.clip(hsv[:,:,2] * factor, 0, 255)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

def add_noise(img):
    noise = np.random.normal(0, 15, img.shape)
    img = img + noise
    return np.clip(img, 0, 255).astype(np.uint8)

def random_blur(img):
    k = random.choice([3,5])
    return cv2.GaussianBlur(img, (k,k), 0)

def preprocess(img):
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype("float") / 255.0
    return img

# ---------------- LOAD DATA -----------------------

data = []
labels = []

for folder, label in [(REAL_DIR, "real"), (FAKE_DIR, "fake")]:
    for img_name in os.listdir(folder):
        path = os.path.join(folder, img_name)
        img = cv2.imread(path)

        if img is None:
            continue

        # base
        data.append(preprocess(img))
        labels.append(label)

        # augmented samples
        for _ in range(4):
            aug = img.copy()
            if random.random() > 0.5:
                aug = adjust_brightness(aug)
            if random.random() > 0.5:
                aug = add_noise(aug)
            if random.random() > 0.5:
                aug = random_blur(aug)
            data.append(preprocess(aug))
            labels.append(label)

data = np.array(data)
labels = np.array(labels)

le = LabelEncoder()
labels_enc = le.fit_transform(labels)
labels_cat = to_categorical(labels_enc, 2)

# ---------------- TRAIN TEST SPLIT --------------------

X_train, X_test, y_train, y_test = train_test_split(
    data, labels_cat, test_size=0.2, shuffle=True, stratify=labels
)

# ---------------- CNN MODEL ---------------------------

model = Sequential([
    Conv2D(32, (3,3), activation="relu", input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation="relu"),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(64, activation="relu"),
    Dropout(0.4),
    Dense(2, activation="softmax")
])

model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

# ---------------- TRAIN ------------------------------

print("Training liveness model...")
model.fit(X_train, y_train, epochs=12, batch_size=32, validation_data=(X_test, y_test))

# ---------------- SAVE -------------------------------

model.save("liveness.h5")
print("Saved as liveness.h5")

with open("le.pickle", "wb") as f:
    f.write(pickle.dumps(le))

print("Saved label encoder as le.pickle")
