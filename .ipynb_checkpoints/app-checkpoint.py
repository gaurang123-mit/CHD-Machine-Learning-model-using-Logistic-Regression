from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd
from sklearn import preprocessing

app = Flask(__name__)

# Load the trained model
model = joblib.load('heartrate.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        # Retrieve form data
        Sex_male = 1 if request.form['gender'] == 'Male' else 0
        age = int(request.form['age'])
        cigsPerDay = int(request.form['cigsPerDay'])
        totChol = float(request.form['totChol'])
        sysBP = float(request.form['sysBP'])
        glucose = float(request.form['glucose'])

        # Prepare the feature array
        features = np.array([[age, Sex_male, cigsPerDay, totChol, sysBP, glucose]])

        # Normalize the features
        features = preprocessing.StandardScaler().fit_transform(features)

        # Make prediction
        prediction = model.predict(features)
        probability = model.predict_proba(features)[0][1]  # Probability of class '1'

        if prediction[0] == 1:
            result = f"The individual is **likely** to develop CHD within 10 years. (Probability: {probability*100:.2f}%)"
        else:
            result = f"The individual is **not likely** to develop CHD within 10 years. (Probability: {probability*100:.2f}%)"

        return render_template('index.html', prediction=result)

if __name__ == '__main__':
    app.run(debug=True)

