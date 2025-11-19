"""Simple preprocessing pipeline:
- loads CSV
- handles missing values
- scales numeric features (StandardScaler)
- returns X, y and saves preprocessed csv (optional)
"""
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import joblib
import argparse, os
def preprocess(input_csv, out_csv=None):
    df = pd.read_csv(input_csv)
    # basic cleaning
    # Fill missing numeric values with median
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    imputer = SimpleImputer(strategy='median')
    df[num_cols] = imputer.fit_transform(df[num_cols])
    # separate target
    if 'readmit_30d' not in df.columns:
        raise ValueError('Expected target column readmit_30d')
    y = df['readmit_30d']
    X = df.drop(columns=['readmit_30d'])
    # scale numeric features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X = pd.DataFrame(X_scaled, columns=X.columns)
    if out_csv:
        out = pd.concat([X, y.reset_index(drop=True)], axis=1)
        os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        out.to_csv(out_csv, index=False)
    # save transformers
    joblib.dump(imputer, 'src/imputer.joblib')
    joblib.dump(scaler, 'src/scaler.joblib')
    return X, y
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--in', dest='inp', default='data/sample_readmission.csv')
    parser.add_argument('--out', default=None)
    args = parser.parse_args()
    preprocess(args.inp, args.out)
