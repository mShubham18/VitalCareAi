from flask import Flask, request, jsonify, render_template
import os
from flask_cors import CORS, cross_origin
from cnnClassifier.utils.common import decodeImage
from cnnClassifier.pipeline.prediction import PredictionPipeline
import cv2
import tensorflow as tf
import numpy as np
import pickle
import pandas as pd

# Set environment variables
os.putenv("LANG", "en_US.UTF-8")
os.putenv("LC_ALL", "en_US.UTF-8")

app = Flask(__name__)
CORS(app)

with open("model/model.pkl","rb") as file:
        model = pickle.load(file)

with open("model/scaler.pkl","rb") as file:
        scaler = pickle.load(file)

app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load models
skin_model = tf.keras.models.load_model('model/skin_model.h5')
vgg_model = tf.keras.applications.VGG19(weights='imagenet', include_top=False, input_shape=(180, 180, 3))
# Class labels
skin_class_names = ['Psoriasis pictures Lichen Planus and related diseases', 'vitiligo', 'Acne and Rosacea Photos', 'Normal', 'Tinea Ringworm Candidiasis and other Fungal Infections', 'Eczema Photos']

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

# Create a client application class
class ClientApp:
    def __init__(self):
        self.filename = "inputImage.jpg"
        self.classifier = PredictionPipeline(self.filename)

# Initialize ClientApp
clApp = ClientApp()

@app.route("/", methods=["GET"])
@cross_origin()
def home():
    return render_template("homepage.html")

@app.route("/service")
@cross_origin()
def service():
    return render_template("index.html")

@app.route("/train", methods=["GET", "POST"])
@cross_origin()
def trainRoute():
    os.system("python main.py")
    return "Training done successfully!"

@app.route("/predict", methods=["POST"])
@cross_origin()
def predictRoute():
    try:
        image = request.json["image"]
        decodeImage(image, clApp.filename)
        result = clApp.classifier.predict()  # This should return "Normal" or "Tumor"
        
        # Return the plain string result, ensuring no object wrapping
        return result  # Directly returning the string "Normal" or "Tumor"
        
    except Exception as e:
        print(f"Error occurred: {e}")  # This will help in debugging
        return str(e), 500  # Return error message and HTTP 500 status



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

    return render_template('skin.html', prediction=prediction, image_url=image_url)

@app.route("/diabetes",methods=["GET","POST"])
def main():
    return render_template("diabetes.html", prediction=None)

@app.route("/submit",methods=["POST"])
def submit():
        if request.method=="POST":
            try:
                Pregnancies = float(request.form["Pregnancies"])
                Glucose= float(request.form["Glucose"])
                BloodPressure= float(request.form["BloodPressure"])
                SkinThickness= float(request.form["SkinThickness"])
                Insulin= float(request.form["Insulin"])
                BMI= float(request.form["BMI"])
                DiabetesPedigreeFunction= float(request.form["DiabetesPedigreeFunction"])
                Age= float(request.form["Age"])
                input_values = (Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age)
                input_array = np.asarray(input_values)
                input_array_reshaped = input_array.reshape(1,-1)

                input_data_scaled = scaler.transform(pd.DataFrame(input_array_reshaped,columns=["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]))

                predicted_output = model.predict(input_data_scaled)[0]

                return render_template("diabetes.html",prediction = int(predicted_output))
            except Exception as e:
                 print(f"Unknown Error: {e}")
        

if __name__ == "__main__":
    #app.run(host="0.0.0.0", port=8080, debug=True)  # for LOCALHOST
    # app.run(host="0.0.0.0", port=8080)  # for AWS
    app.run(host="0.0.0.0", port=80,debug=True)  # for AZURE
