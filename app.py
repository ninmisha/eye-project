from flask import Flask, render_template, request
import numpy as np
import cv2
from tensorflow.keras.models import load_model

app = Flask(__name__)
model = load_model("model/eye_model.h5")
classes = ["Astigmatism", "cataract", "glaucoma", "normal"]

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    # Debug: print what files are received
    print("Files received:", request.files)
    print("Form data:", request.form)

    if 'image' not in request.files:
        print("ERROR: 'image' key not in request.files")
        return render_template("index.html", prediction="No file uploaded", confidence=0)

    file = request.files['image']
    print("Filename:", file.filename)
    print("Content type:", file.content_type)

    if file.filename == '':
        return render_template("index.html", prediction="No file selected", confidence=0)

    # Read and decode image
    file_bytes = file.read()
    print("File size (bytes):", len(file_bytes))

    if len(file_bytes) == 0:
        return render_template("index.html", prediction="Empty file received", confidence=0)

    np_arr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if img is None:
        return render_template("index.html", prediction="Could not decode image", confidence=0)

    # Resize and normalize
    img = cv2.resize(img, (224, 224)) / 255.0
    img = np.expand_dims(img, axis=0)

    # Predict
    pred = model.predict(img)
    result = classes[np.argmax(pred)]
    confidence = round(float(np.max(pred)) * 100, 2)

    return render_template("index.html", prediction=result, confidence=confidence)

if __name__ == "__main__":
    app.run(debug=True)