from sklearn.linear_model import LogisticRegression
import joblib
import pandas as pd

data = pd.read_csv('newdataset.csv')

X = data[['male', 'age', 'currentSmoker', 'cigsPerDay',
           'BPMeds', 'prevalentStroke', 'prevalentHyp', 'diabetes',
           'totChol', 'sysBP', 'diaBP', 'BMI', 'heartRate', 'glucose']]
y = data['TenYearCHD']

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', LogisticRegression(max_iter=2000))
])

pipeline.fit(X_train, y_train)
joblib.dump(pipeline, 'picklefile.pkl')
