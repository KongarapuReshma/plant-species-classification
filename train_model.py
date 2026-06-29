"""
Plant Species Classification Using Deep Learning
--------------------------------------------------
Trains two models on a leaf-image dataset:
  1. A custom CNN built from scratch (Conv2D + MaxPool2D stack)
  2. A transfer-learning model using MobileNet (pretrained on ImageNet)

Both models classify leaf images into 5 plant species:
Apple, Corn, Grape, Peach, Tomato.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
import os
import glob
import tensorflow as tf
from tqdm import tqdm
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from keras.models import Model, Sequential, load_model
from keras.layers import (
    Dense, Dropout, Flatten, Conv2D, MaxPool2D,
    BatchNormalization, AveragePooling2D, GlobalAveragePooling2D, Input
)
from keras.preprocessing.image import ImageDataGenerator
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

# ---------------------------------------------------------------------
# 1. Data loading
# ---------------------------------------------------------------------
data_dir = r"data\train"

classes_found = []
for file in os.listdir(data_dir):
    classes_found += [file]
print(classes_found)
print(len(classes_found))

# ---------------------------------------------------------------------
# 2. Preprocessing / data generators
# ---------------------------------------------------------------------
img_height, img_width = 256, 256
batch_size = 20

train_datagen = ImageDataGenerator(rescale=1. / 255, validation_split=0.3)

train_generator = train_datagen.flow_from_directory(
    data_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode="categorical",
    subset="training",
)

test_generator = train_datagen.flow_from_directory(
    data_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode="categorical",
    subset="validation",
)

# ---------------------------------------------------------------------
# 3. Metrics
# ---------------------------------------------------------------------
precision = tf.keras.metrics.Precision()
recall = tf.keras.metrics.Recall()
sensitivity = tf.keras.metrics.SensitivityAtSpecificity(0.1)
specificity = tf.keras.metrics.SpecificityAtSensitivity(0.1)


def plot_confusion_matrix(
    y_true, y_pred, classes, normalize=False, title=None, cmap=plt.cm.Blues
):
    """
    This function prints and plots the confusion matrix.
    Normalization can be applied by setting `normalize=True`.
    """
    cm = confusion_matrix(y_true, y_pred)

    # Only use the labels that appear in the data
    classes = classes
    if normalize:
        cm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
        print("Normalized confusion matrix")
    else:
        print("Confusion matrix, without normalization")

    print(cm)

    fig, ax = plt.subplots()
    im = ax.imshow(cm, interpolation="nearest", cmap=cmap)
    ax.figure.colorbar(im, ax=ax)
    # We want to show all ticks...
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        # ... and label them with the respective list entries
        xticklabels=classes,
        yticklabels=classes,
        title=title,
        ylabel="True label",
        xlabel="Predicted label",
    )

    # Rotate the tick labels and set their alignment.
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Loop over data dimensions and create text annotations.
    fmt = ".2f" if normalize else "d"
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], fmt),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    return ax


# ---------------------------------------------------------------------
# 4. Custom CNN model
# ---------------------------------------------------------------------
model = Sequential()
model.add(
    Conv2D(
        filters=32,
        kernel_size=(5, 5),
        padding="Same",
        activation="relu",
        input_shape=(img_height, img_width, 3),
    )
)
model.add(Conv2D(filters=32, kernel_size=(5, 5), padding="Same", activation="relu"))
model.add(MaxPool2D(pool_size=(2, 2)))
model.add(Conv2D(filters=64, kernel_size=(3, 3), padding="Same", activation="relu"))
model.add(Conv2D(filters=64, kernel_size=(3, 3), padding="Same", activation="relu"))
model.add(MaxPool2D(pool_size=(2, 2), strides=(2, 2)))
model.add(Flatten())
model.add(Dense(256, activation="relu"))
model.add(Dense(5, activation="softmax"))
model.summary()

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy", precision, recall, sensitivity, specificity],
)

hist = model.fit(train_generator, epochs=50, validation_data=test_generator)
model.save("models/cnn.h5")

fig, ax = plt.subplots(2, 1)
ax[0].plot(hist.history["accuracy"], color="b", label="Training accuracy")
ax[0].plot(hist.history["val_accuracy"], color="r", label="Validation accuracy")
legend = ax[0].legend(loc="best", shadow=True)

ax[1].plot(hist.history["loss"], color="b", label="Training loss")
ax[1].plot(hist.history["val_loss"], color="r", label="validation loss")
legend = ax[1].legend(loc="best", shadow=True)

# ---------------------------------------------------------------------
# 5. Transfer learning model (MobileNet)
# ---------------------------------------------------------------------
base_model = tf.keras.applications.MobileNet(
    input_shape=(img_height, img_width, 3), include_top=False, weights="imagenet"
)

model1 = Sequential()
model1.add(base_model)
model1.add(GlobalAveragePooling2D())
model1.add(Dense(64, activation="relu"))
model1.add(BatchNormalization())
model1.add(Dropout(0.2))
model1.add(Dense(5, activation="sigmoid"))
model1.summary()

model1.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy", precision, recall, sensitivity, specificity],
)

hist = model1.fit(train_generator, epochs=50, validation_data=test_generator)
model1.save("models/mobilenet.h5")

fig, ax = plt.subplots(2, 1)
ax[0].plot(hist.history["accuracy"], color="b", label="Training accuracy")
ax[0].plot(hist.history["val_accuracy"], color="r", label="Validation accuracy")
legend = ax[0].legend(loc="best", shadow=True)

ax[1].plot(hist.history["loss"], color="b", label="Training loss")
ax[1].plot(hist.history["val_loss"], color="r", label="validation loss")
legend = ax[1].legend(loc="best", shadow=True)

# ---------------------------------------------------------------------
# 6. Metric comparison bar charts (custom CNN vs MobileNet)
# ---------------------------------------------------------------------
plt.figure(figsize=(6, 5))
values = [1132, 9963, 6221, 9998, 9978, 9978]
labels = [
    "loss",
    "accuracy",
    "precision",
    "recall",
    "sensitivity_at_specificity",
    "specificity_at_sensitivity",
]
plt.bar(labels, values)
plt.show()

plt.figure(figsize=(6, 5))
values = [170, 9957, 9957, 9952, 9997, 99947]
labels = [
    "loss",
    "accuracy",
    "precision",
    "recall",
    "sensitivity_at_specificity",
    "specificity_at_sensitivity",
]
plt.bar(labels, values)
plt.show()
