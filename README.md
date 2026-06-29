# Plant Species Classification Using Deep Learning

A deep learning project that classifies plant species from leaf images using
two approaches: a custom Convolutional Neural Network (CNN) built from
scratch, and a transfer-learning model based on MobileNet. The trained model
is served through a Flask web application where users can upload a leaf
image and get a prediction.

Findings from this project were published in the *Journal of Information and
Computational Science* (UGC CARE Group-II Certified).

## Problem

Manually identifying plant species/diseases from leaf images is slow and
requires domain expertise. This project automates that classification using
image-based deep learning, predicting between 5 plant species: **Apple,
Corn, Grape, Peach, and Tomato**.

## Approach

1. **Data preprocessing** — leaf images loaded and augmented using
   `ImageDataGenerator` (rescaling, train/validation split).
2. **Custom CNN** — a 4-layer Conv2D + MaxPool2D architecture trained from
   scratch on the labeled image dataset.
3. **Transfer learning** — a MobileNet backbone (pretrained on ImageNet)
   with a custom classification head (GlobalAveragePooling, Dense,
   BatchNormalization, Dropout) fine-tuned on the same dataset.
4. **Evaluation** — both models evaluated with accuracy, precision, recall,
   sensitivity, and specificity; results visualized with confusion matrices
   and bar charts.
5. **Deployment** — the best-performing model (MobileNet) is served via a
   Flask app with a simple upload-and-predict UI.

## Tech Stack

- **Python**, **TensorFlow / Keras** — model building and training
- **OpenCV / PIL**, `ImageDataGenerator` — image preprocessing and augmentation
- **scikit-learn** — confusion matrix and evaluation metrics
- **Matplotlib** — training curves and metric visualizations
- **Flask** — web app for serving predictions

## Project Structure

```
plant-species-classification/
├── train_model.py        # Data preprocessing + CNN & MobileNet training
├── app.py                 # Flask app serving predictions
├── requirements.txt
├── templates/              # HTML templates for the Flask app
│   ├── index.html
│   ├── about.html
│   ├── upload.html
│   └── template.html
├── models/                 # Saved trained models (.h5)
└── images/                 # Uploaded images at inference time
```

## Results

Both the custom CNN and the MobileNet transfer-learning model were evaluated
on a held-out validation split. The MobileNet-based model achieved stronger
generalization performance, which is why it was selected for the deployed
Flask application.

## Running locally

```bash
pip install -r requirements.txt
python train_model.py   # trains and saves both models
python app.py            # starts the Flask app at localhost:5000
```

## Note

This repository reconstructs the implementation from the original academic
project report. Trained model weights (`.h5` files) and the image dataset
are not included due to size; `train_model.py` will regenerate them given
the same dataset structure (`data/train/<class_name>/*.jpg`).
