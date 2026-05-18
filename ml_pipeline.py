import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

def clean_dataset(df):
    if 'id' in df.columns:
        df = df.drop('id', axis=1)
        
    df = df.replace('?', np.nan)
    df = df.replace('\t?', np.nan)
    df = df.replace('\t', np.nan)
    
    for col in df.columns:
        if df[col].dtype == 'object' or pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].apply(lambda x: str(x).strip() if pd.notnull(x) else x)
            df[col] = df[col].replace('ckd\t', 'ckd')
            df[col] = df[col].replace('\tno', 'no')
            df[col] = df[col].replace('\tyes', 'yes')
            df[col] = df[col].replace(' yes', 'yes')

    numeric_cols = ['age', 'bp', 'sg', 'al', 'su', 'bgr', 'bu', 'sc', 'sod', 'pot', 'hemo', 'pcv', 'wc', 'rc']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    return df

def train_model(csv_path, output_model_path):
    print("Loading data...")
    df = pd.read_csv(csv_path)
    
    print("Cleaning data...")
    df = clean_dataset(df)
    
    X = df.drop('classification', axis=1)
    y = df['classification'].astype(str).str.lower().str.strip()
    
    y = y.apply(lambda x: 0 if 'notckd' in x else 1)
    
    cat_cols = X.select_dtypes(include=['object', 'string', 'category']).columns
    num_cols = X.select_dtypes(exclude=['object', 'string', 'category']).columns

    cat_imputer = SimpleImputer(strategy='most_frequent')
    X[cat_cols] = cat_imputer.fit_transform(X[cat_cols])
    
    num_imputer = SimpleImputer(strategy='mean')
    X[num_cols] = num_imputer.fit_transform(X[num_cols])
    
    label_encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        label_encoders[col] = le

    X_train_orig, X_test, y_train_orig, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Generating Synthetic Data (Augmentation) to reach 5000 samples...")
    target_size = 5000
    current_size = len(X_train_orig)
    samples_to_generate = target_size - current_size
    
    if samples_to_generate > 0:
        indices = np.random.choice(X_train_orig.index, size=samples_to_generate, replace=True)
        X_synthetic = X_train_orig.loc[indices].copy()
        y_synthetic = y_train_orig.loc[indices].copy()
        
        for col in num_cols:
            std_dev = X_train_orig[col].std()
            if std_dev > 0:
                noise = np.random.normal(0, std_dev * 0.05, size=samples_to_generate)
                X_synthetic[col] = X_synthetic[col] + noise
                
        X_train = pd.concat([X_train_orig, X_synthetic]).reset_index(drop=True)
        y_train = pd.concat([y_train_orig, y_synthetic]).reset_index(drop=True)
    else:
        X_train, y_train = X_train_orig, y_train_orig
        
    print(f"Total training samples after augmentation: {len(X_train)}")
    
    print("Training Random Forest...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {acc:.4f}")
    
    os.makedirs(os.path.dirname(output_model_path), exist_ok=True)
    
    model_package = {
        'model': clf,
        'cat_imputer': cat_imputer,
        'num_imputer': num_imputer,
        'label_encoders': label_encoders,
        'cat_cols': cat_cols,
        'num_cols': num_cols,
        'expected_columns': X.columns.tolist()
    }
    
    joblib.dump(model_package, output_model_path)
    print(f"Model saved to {output_model_path}")

if __name__ == "__main__":
    desktop_path = os.path.join(os.path.expanduser('~'), 'Masaüstü')
    csv_file = os.path.join(desktop_path, 'kidney_disease.csv')
    
    if os.path.exists(csv_file):
        train_model(csv_file, 'models/ckd_model_package.pkl')
    else:
        print(f"File not found: {csv_file}")
