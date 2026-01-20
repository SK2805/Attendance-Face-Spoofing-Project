# train_liveness_mesh.py
import os
import cv2
import numpy as np
import random
import pickle
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from keras.utils import to_categorical
from keras.models import Model
from keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout, concatenate
from keras.optimizers import Adam
import mediapipe as mp

# ---------------- CONFIG ----------------
REAL_DIR = "sample_liveness_data/real"
FAKE_DIR = "sample_liveness_data/fake"
IMG_SIZE = 32
EPOCHS = 12
BATCH_SIZE = 32
OUT_MODEL = "liveness_mesh.h5"
OUT_LE = "le_mesh.pickle"

mp_face_mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True,
                                               max_num_faces=1,
                                               refine_landmarks=True,
                                               min_detection_confidence=0.5)

# ---------------- utility functions ----------------

# indices chosen from MediaPipe Face Mesh (commonly used)
IDX = {
    "left_eye": 33,        # approx outer left eye
    "right_eye": 263,      # approx outer right eye
    "nose_tip": 1,
    "mouth_left": 61,
    "mouth_right": 291,
    "chin": 199,
    "left_eye_top": 159,
    "left_eye_bottom": 145,
    "right_eye_top": 386,
    "right_eye_bottom": 374
}

def preprocess_img(img):
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype("float") / 255.0
    return img

def extract_landmark_features(landmarks, bbox):
    # landmarks: list of (x,y) in image coords
    # bbox: (x_min, y_min, w, h)
    x_min, y_min, w, h = bbox
    if w == 0 or h == 0:
        return None
    # Normalize coordinates relative to bbox
    norm = []
    try:
        def n(idx):
            x, y = landmarks[idx]
            return ((x - x_min) / w, (y - y_min) / h)
        # simple set of distances / ratios
        le = n(IDX["left_eye"])
        re = n(IDX["right_eye"])
        nose = n(IDX["nose_tip"])
        ml = n(IDX["mouth_left"])
        mr = n(IDX["mouth_right"])
        chin = n(IDX["chin"])
        # distances
        eye_dist = ((le[0] - re[0])**2 + (le[1] - re[1])**2) ** 0.5
        nose_chin = ((nose[0] - chin[0])**2 + (nose[1] - chin[1])**2) ** 0.5
        mouth_width = ((ml[0] - mr[0])**2 + (ml[1] - mr[1])**2) ** 0.5
        left_eye_open = abs(n(IDX["left_eye_top"])[1] - n(IDX["left_eye_bottom"])[1])
        right_eye_open = abs(n(IDX["right_eye_top"])[1] - n(IDX["right_eye_bottom"])[1])
        # Build feature vector
        norm = [eye_dist, nose_chin, mouth_width, left_eye_open, right_eye_open, le[0], le[1], re[0], re[1]]
        return np.array(norm, dtype="float32")
    except Exception:
        return None

def align_face_using_mesh(image, landmarks):
    # landmarks: list of normalized (x,y) from MediaPipe in image coords
    # We'll perform a similarity transform so eyes become horizontal and centered.
    h, w = image.shape[:2]
    left = landmarks[IDX["left_eye"]]
    right = landmarks[IDX["right_eye"]]
    # compute eye centers in pixel coords
    left_pt = np.array(left)
    right_pt = np.array(right)
    # desired positions (we'll map to canonical positions within a 200x200 canvas)
    dst_left = np.array([60, 100])
    dst_right = np.array([140, 100])
    src = np.array([left_pt, right_pt], dtype=np.float32)
    dst = np.array([dst_left / np.array([w, h]) * np.array([200,200]),
                    dst_right / np.array([w, h]) * np.array([200,200])], dtype=np.float32)
    # Because it's small, instead just compute angle and scale from eye vector
    eye_center = (left_pt + right_pt) / 2.0
    dx, dy = right_pt - left_pt
    angle = np.degrees(np.arctan2(dy, dx))
    # Compute similarity transform using eye center as center
    # scale to make eye distance ~ 80 pixels in final 200x200 crop
    current_dist = np.linalg.norm(right_pt - left_pt)
    if current_dist < 1e-6:
        scale = 1.0
    else:
        scale = 80.0 / current_dist
    M = cv2.getRotationMatrix2D(tuple(eye_center), angle, scale)
    # translate so that eye_center maps near (100,100)
    tx = 100 - eye_center[0] * scale
    ty = 100 - eye_center[1] * scale
    M[0,2] += tx
    M[1,2] += ty
    warped = cv2.warpAffine(image, M, (200, 200), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # We'll return the centered 200x200 crop (then caller can resize to IMG_SIZE)
    return warped

# ---------------- build dataset ----------------

def build_dataset():
    data_imgs = []
    data_feats = []
    labels = []
    for folder, lab in [(REAL_DIR, "real"), (FAKE_DIR, "fake")]:
        if not os.path.exists(folder):
            print(f"[WARN] {folder} not found, skipping")
            continue
        for fname in os.listdir(folder):
            path = os.path.join(folder, fname)
            img = cv2.imread(path)
            if img is None:
                continue
            # MediaPipe expects RGB
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = mp_face_mesh.process(rgb)
            if not results.multi_face_landmarks:
                # skip images without mesh detected
                continue
            face_landmarks = results.multi_face_landmarks[0]
            h, w = img.shape[:2]
            # convert normalized landmarks to pixel coords list
            landmarks = [(int(p.x * w), int(p.y * h)) for p in face_landmarks.landmark]
            # compute bounding box from landmarks
            xs = [p[0] for p in landmarks]
            ys = [p[1] for p in landmarks]
            x_min = max(0, min(xs))
            y_min = max(0, min(ys))
            x_max = min(w, max(xs))
            y_max = min(h, max(ys))
            bbox = (x_min, y_min, max(1, x_max - x_min), max(1, y_max - y_min))
            feats = extract_landmark_features(landmarks, bbox)
            if feats is None:
                continue
            # Align using mesh
            aligned = align_face_using_mesh(img, landmarks)
            # crop center 150x150 then resize to IMG_SIZE
            crop = aligned[25:175, 25:175]  # 150x150
            if crop.shape[0] <= 0 or crop.shape[1] <= 0:
                continue
            img_in = preprocess_img(crop)
            data_imgs.append(img_in)
            data_feats.append(feats)
            labels.append(lab)

            # Augment a few times (brightness / small rotation)
            for _ in range(2):
                aug = crop.copy()
                if random.random() > 0.5:
                    factor = random.uniform(0.6, 1.4)
                    hsv = cv2.cvtColor(aug, cv2.COLOR_BGR2HSV)
                    hsv[:,:,2] = np.clip(hsv[:,:,2] * factor, 0, 255)
                    aug = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
                if random.random() > 0.6:
                    ang = random.uniform(-10, 10)
                    M = cv2.getRotationMatrix2D((aug.shape[1]//2, aug.shape[0]//2), ang, 1.0)
                    aug = cv2.warpAffine(aug, M, (aug.shape[1], aug.shape[0]), borderMode=cv2.BORDER_REPLICATE)
                img_in = preprocess_img(aug)
                data_imgs.append(img_in)
                data_feats.append(feats)  # same features (approx)
                labels.append(lab)

    data_imgs = np.array(data_imgs, dtype="float32")
    data_feats = np.array(data_feats, dtype="float32")
    labels = np.array(labels)
    print("Built dataset:", data_imgs.shape, data_feats.shape, labels.shape)
    return data_imgs, data_feats, labels

# ---------------- build and train model ----------------

def build_model(img_shape=(IMG_SIZE, IMG_SIZE, 3), feat_len=9):
    # image branch
    img_in = Input(shape=img_shape, name="img_in")
    x = Conv2D(32, (3,3), activation="relu")(img_in)
    x = MaxPooling2D(2,2)(x)
    x = Conv2D(64, (3,3), activation="relu")(x)
    x = MaxPooling2D(2,2)(x)
    x = Flatten()(x)
    x = Dense(64, activation="relu")(x)

    # feature branch
    feat_in = Input(shape=(feat_len,), name="feat_in")
    f = Dense(32, activation="relu")(feat_in)
    f = Dense(16, activation="relu")(f)

    # merge
    m = concatenate([x, f])
    m = Dense(64, activation="relu")(m)
    m = Dropout(0.4)(m)
    out = Dense(2, activation="softmax")(m)

    model = Model(inputs=[img_in, feat_in], outputs=out)
    model.compile(optimizer=Adam(learning_rate=1e-4), loss="binary_crossentropy", metrics=["accuracy"])
    return model

def main():
    X_img, X_feat, y = build_dataset()
    if len(X_img) == 0:
        print("No data found for training. Make sure sample_liveness_data/real and /fake exist.")
        return

    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    y_cat = to_categorical(y_enc, 2)

    X_img_train, X_img_test, X_feat_train, X_feat_test, y_train, y_test = train_test_split(
        X_img, X_feat, y_cat, test_size=0.2, random_state=42, stratify=y
    )

    model = build_model(img_shape=(IMG_SIZE, IMG_SIZE, 3), feat_len=X_feat.shape[1])
    print(model.summary())
    model.fit([X_img_train, X_feat_train], y_train,
              validation_data=([X_img_test, X_feat_test], y_test),
              epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=1)

    model.save(OUT_MODEL)
    with open(OUT_LE, "wb") as f:
        pickle.dump(le, f)
    print("Saved model:", OUT_MODEL)
    print("Saved label encoder:", OUT_LE)

if __name__ == "__main__":
    main()
