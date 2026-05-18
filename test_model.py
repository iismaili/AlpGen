import joblib
import pandas as pd
import numpy as np

model_path = 'models/ckd_model_package.pkl'
model_package = joblib.load(model_path)
clf = model_package['model']
expected_columns = model_package['expected_columns']
print("Expected cols:", expected_columns)
print("Num cols:", model_package['num_cols'].tolist())
print("Cat cols:", model_package['cat_cols'].tolist())

input_data = {
    'age': 50.0, 'bp': 80.0, 'sg': 1.020, 'al': 0, 'su': 0,
    'rbc': 'normal', 'pc': 'normal', 'pcc': 'notpresent', 'ba': 'notpresent',
    'bgr': 120.0, 'bu': 36.0, 'sc': 1.2, 'sod': 135.0, 'pot': 4.5,
    'hemo': 15.0, 'pcv': 44.0, 'wc': 7800.0, 'rc': 5.2,
    'htn': 'no', 'dm': 'no', 'cad': 'no', 'appet': 'good', 'pe': 'no', 'ane': 'no'
}

df_input = pd.DataFrame([input_data])[expected_columns]

cat_cols = model_package['cat_cols']
num_cols = model_package['num_cols']
cat_imputer = model_package['cat_imputer']
num_imputer = model_package['num_imputer']
label_encoders = model_package['label_encoders']

df_input[cat_cols] = cat_imputer.transform(df_input[cat_cols])
df_input[num_cols] = num_imputer.transform(df_input[num_cols])

for col in cat_cols:
    le = label_encoders[col]
    df_input[col] = df_input[col].map(lambda s: s if s in le.classes_ else le.classes_[0])
    df_input[col] = le.transform(df_input[col].astype(str))

prob = clf.predict_proba(df_input)[0]
print("Prediction probs:", prob)

input_data['al'] = 5
input_data['bgr'] = 400
input_data['sc'] = 10.0
input_data['hemo'] = 8.0
input_data['htn'] = 'yes'

df_input = pd.DataFrame([input_data])[expected_columns]
df_input[cat_cols] = cat_imputer.transform(df_input[cat_cols])
df_input[num_cols] = num_imputer.transform(df_input[num_cols])
for col in cat_cols:
    le = label_encoders[col]
    df_input[col] = df_input[col].map(lambda s: s if s in le.classes_ else le.classes_[0])
    df_input[col] = le.transform(df_input[col].astype(str))

prob = clf.predict_proba(df_input)[0]
print("Prediction probs (extreme CKD):", prob)
