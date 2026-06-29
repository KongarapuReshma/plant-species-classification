"""
Flask web application for Plant Species Classification.

Serves a simple UI where a user uploads a leaf image and the trained
MobileNet model predicts which of 5 plant species it belongs to.
"""

from flask import Flask, request, render_template, send_from_directory
import os
import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model

app = Flask(__name__)
app.secret_key = "random string"

classes = [
    "It belongs to Apple species",
    "It belongs to Corn species",
    "It belongs to Grape species",
    "It belongs to Peach species",
    "It belongs to Tomato species",
]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/upload")
def upload():
    return render_template("upload.html")


@app.route("/upload1/<filename>")
def send_image(filename):
    return send_from_directory("images", filename)


@app.route("/upload1", methods=["POST", "GET"])
def upload1():
    if request.method == "POST":
        myfile = request.files["file"]
        fn = myfile.filename
        mypath = os.path.join("images/", fn)
        myfile.save(mypath)

        print("{} is the file name".format(fn))
        print("Accept incoming file:", fn)
        print("Save it to:", mypath)

        new_model = load_model(r"visualizations/mobilenet.h5")
        test_image = image.load_img(mypath, target_size=(224, 224))
        test_image = image.img_to_array(test_image)
        test_image = test_image / 255
        test_image = np.expand_dims(test_image, axis=0)

        result = new_model.predict(test_image)
        prediction = classes[np.argmax(result)]

        return render_template("template.html", image_name=fn, text=prediction)


if __name__ == "__main__":
    app.run(debug=True)
