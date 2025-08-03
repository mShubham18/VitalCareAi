from flask import Flask, request, render_template
import os
import cv2
import numpy as np
import tensorflow as tf

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load models
skin_model = tf.keras.models.load_model('model/skin_model_74acc.h5')
kidney_model = tf.keras.models.load_model('model/kidney_model.h5')
vgg_model = tf.keras.applications.VGG19(weights='imagenet', include_top=False, input_shape=(224, 224, 3))

# Class labels
skin_class_names = ['Psoriasis pictures Lichen Planus and related diseases', 'vitiligo', 'Acne and Rosacea Photos', 'Normal', 'Tinea Ringworm Candidiasis and other Fungal Infections', 'Eczema Photos']
kidney_class_names = ['Normal', 'Cyst', 'Stone', 'Tumor']  # Change as per your model

# Prediction function for skin
def predict_skin(image_path):
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (180, 180))
    img = np.expand_dims(img, axis=0)
    features = vgg_model.predict(img)
    features = features.reshape(1, -1)
    pred = skin_model.predict(features)
    pred_class = np.argmax(pred, axis=1)[0]
    return skin_class_names[pred_class]

# Prediction function for kidney
def predict_kidney(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (224, 224))  # 🔁 Changed from 180x180 to 224x224
    img = img.astype('float32') / 255.0
    img = np.expand_dims(img, axis=0)
    pred = kidney_model.predict(img)
    pred_class = np.argmax(pred, axis=1)[0]
    return kidney_class_names[pred_class]

@app.route('/skin', methods=['GET', 'POST'])
def index():
    prediction = None
    image_url = None

    if request.method == 'POST':
        file = request.files['image']
        if file:
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filepath)
            prediction = predict_skin(filepath)
            image_url = '/' + filepath

    return render_template('index.html', prediction=prediction, image_url=image_url)

@app.route('/kidney', methods=['GET', 'POST'])
def kidney():
    prediction = None
    image_url = None

    if request.method == 'POST':
        file = request.files['image']
        if file:
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filepath)
            prediction = predict_kidney(filepath)
            image_url = '/' + filepath

    return render_template('kidney.html', prediction=prediction, image_url=image_url)

if __name__ == '__main__':
    app.run(debug=True, port=7000)
