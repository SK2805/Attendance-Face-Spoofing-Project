# train_liveness.py
# Usage example:
# python train_liveness.py --dataset sample_liveness_data --model liveness.h5 --le le.pickle

import matplotlib
matplotlib.use("Agg")

from pyimagesearch.livenessnet import LivenessNet
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from keras.preprocessing.image import ImageDataGenerator
from keras.optimizers import Adam
from keras.utils import to_categorical
from imutils import paths
import matplotlib.pyplot as plt
import numpy as np
import argparse
import pickle
import cv2
import os

def main():
    # construct the argument parser and parse the arguments
    ap = argparse.ArgumentParser()
    ap.add_argument("-d", "--dataset", required=True,
                    help="path to input dataset")
    ap.add_argument("-m", "--model", type=str, required=True,
                    help="path to trained model")
    ap.add_argument("-l", "--le", type=str, required=True,
                    help="path to label encoder")
    ap.add_argument("-p", "--plot", type=str, default="plot.png",
                    help="path to output loss/accuracy plot")
    args = vars(ap.parse_args())

    # initialize training parameters
    INIT_LR = 1e-4
    BS = 8
    EPOCHS = 50

    # grab list of image paths
    print("[INFO] loading images...")
    imagePaths = list(paths.list_images(args["dataset"]))
    data = []
    labels = []

    # load and preprocess images, extract labels from folder names
    for imagePath in imagePaths:
        label = imagePath.split(os.path.sep)[-2]
        image = cv2.imread(imagePath)
        image = cv2.resize(image, (32, 32))
        data.append(image)
        labels.append(label)

    data = np.array(data, dtype="float") / 255.0

    # encode labels and do one-hot encoding dynamically
    le = LabelEncoder()
    labels = le.fit_transform(labels)
    num_classes = len(np.unique(labels))
    labels = to_categorical(labels, num_classes)

    print(f"[INFO] Unique labels: {le.classes_}")
    print(f"[INFO] Number of classes: {num_classes}")

    # split train/test data
    (trainX, testX, trainY, testY) = train_test_split(data, labels,
                                                      test_size=0.25, random_state=42)

    # data augmentation
    aug = ImageDataGenerator(rotation_range=20, zoom_range=0.15,
                             width_shift_range=0.2, height_shift_range=0.2,
                             shear_range=0.15, horizontal_flip=True,
                             fill_mode="nearest")

    # compile model
    print("[INFO] compiling model...")
    opt = Adam(learning_rate=INIT_LR, decay=INIT_LR / EPOCHS)
    model = LivenessNet.build(width=32, height=32, depth=3, classes=num_classes)
    model.compile(loss="binary_crossentropy", optimizer=opt, metrics=["accuracy"])

    # train model; use fit() not deprecated fit_generator()
    print(f"[INFO] training network for {EPOCHS} epochs...")
    H = model.fit(aug.flow(trainX, trainY, batch_size=BS),
                  validation_data=(testX, testY),
                  steps_per_epoch=len(trainX) // BS,
                  epochs=EPOCHS)

    # evaluate model
    print("[INFO] evaluating network...")
    predictions = model.predict(testX, batch_size=BS)
    print(classification_report(testY.argmax(axis=1),
                                predictions.argmax(axis=1),
                                target_names=le.classes_))

    # save model and label encoder
    print(f"[INFO] serializing network to '{args['model']}'...")
    model.save(args["model"])

    print(f"[INFO] serializing label encoder to '{args['le']}'...")
    with open(args["le"], "wb") as f:
        f.write(pickle.dumps(le))

    # plot training loss and accuracy
    plt.style.use("ggplot")
    plt.figure()
    plt.plot(np.arange(0, EPOCHS), H.history["loss"], label="train_loss")
    plt.plot(np.arange(0, EPOCHS), H.history["val_loss"], label="val_loss")
    plt.plot(np.arange(0, EPOCHS), H.history["accuracy"], label="train_acc")
    plt.plot(np.arange(0, EPOCHS), H.history["val_accuracy"], label="val_acc")
    plt.title("Training Loss and Accuracy on Dataset")
    plt.xlabel("Epoch #")
    plt.ylabel("Loss/Accuracy")
    plt.legend(loc="lower left")
    plt.savefig(args["plot"])

if __name__ == "__main__":
    main()
