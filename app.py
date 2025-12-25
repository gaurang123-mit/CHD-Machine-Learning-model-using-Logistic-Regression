from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load the model once
try:
    model = joblib.load('picklefile.pkl')
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    exit(1)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        # Extract form data
        male = 1 if request.form['gender'] == 'Male' else 0
        age = float(request.form['age'])
        currentSmoker = 1 if request.form['smoking_status'] == 'Current Smoker' else 0
        cigsPerDay = float(request.form['cigsPerDay'])
        BPMeds = 1 if request.form['bp_meds'] == 'Yes' else 0
        prevalentStroke = 1 if request.form['stroke_history'] == 'Yes' else 0
        prevalentHyp = 1 if request.form['hypertension'] == 'Yes' else 0
        diabetes = 1 if request.form['diabetes'] == 'Yes' else 0
        totChol = float(request.form['totChol'])
        sysBP = float(request.form['sysBP'])
        diaBP = float(request.form['diaBP'])
        BMI = float(request.form['BMI'])
        heartRate = float(request.form['heartRate'])
        glucose = float(request.form['glucose'])

        # Correct feature order (same as training)
        features = np.array([[male, age, currentSmoker, cigsPerDay, BPMeds,
                              prevalentStroke, prevalentHyp, diabetes,
                              totChol, sysBP, diaBP, BMI, heartRate, glucose]])

        # Make prediction
        prediction = model.predict(features)
        probability = model.predict_proba(features)[0][1]

        # Result message
        if prediction[0] == 1:
            result = f"The individual is **likely** to develop CHD within 10 years. (Probability: {probability*100:.2f}%)"
        else:
            result = f"The individual is **not likely** to develop CHD within 10 years. (Probability: {probability*100:.2f}%)"

        return render_template('index.html', prediction=result)

if __name__ == '__main__':
    app.run(debug=True)