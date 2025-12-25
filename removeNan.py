import pandas as pd

file_path = 'dataset.csv'
data = pd.read_csv(file_path)

columns_to_process = [
    'male', 'age', 'education', 'currentSmoker', 'cigsPerDay',
    'BPMeds', 'prevalentStroke', 'prevalentHyp', 'diabetes',
    'totChol', 'sysBP', 'diaBP', 'BMI', 'heartRate', 'glucose', 'TenYearCHD'
]

for column in columns_to_process:
    mode_value = data[column].mode()[0]
    data[column].fillna(mode_value, inplace=True)


output_file_path = 'newdataset.csv'
data.to_csv(output_file_path, index=False)

print("Null values replaced with mode and saved to", output_file_path)
