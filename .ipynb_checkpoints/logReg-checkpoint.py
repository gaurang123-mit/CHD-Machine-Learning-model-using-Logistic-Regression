from sklearn.linear_model import LogisticRegression
import joblib
import pandas as pd

data = pd.read_csv('newdataset.csv')

X = data[['male', 'age', 'currentSmoker', 'cigsPerDay',
           'BPMeds', 'prevalentStroke', 'prevalentHyp', 'diabetes',
           'totChol', 'sysBP', 'diaBP', 'BMI', 'heartRate', 'glucose']]
y = data['TenYearCHD']

model = LogisticRegression(max_iter=1000)
model.fit(X, y)

joblib.dump(model, 'picklefile.pkl')
