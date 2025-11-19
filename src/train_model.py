"""Train a simple model and save it to disk.
Uses RandomForestClassifier for clarity and reproducibility.
"""
import argparse, os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix
import joblib
from src.data_prep import preprocess
def main(data_csv, out_model):
    X, y = preprocess(data_csv)  # returns scaled DataFrame and Series
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    # simple grid search for two hyperparams
    param_grid = {'n_estimators': [50, 100], 'max_depth': [5, 10, None]}
    rf = RandomForestClassifier(random_state=42)
    clf = GridSearchCV(rf, param_grid, cv=3, scoring='f1', n_jobs=-1)
    clf.fit(X_train, y_train)
    print('Best params:', clf.best_params_)
    preds = clf.predict(X_test)
    print('Classification report:\n', classification_report(y_test, preds))
    print('Confusion matrix:\n', confusion_matrix(y_test, preds))
    os.makedirs(os.path.dirname(out_model), exist_ok=True)
    joblib.dump(clf.best_estimator_, out_model)
    print(f'Model saved to {out_model}')
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data/sample_readmission.csv')
    parser.add_argument('--out', default='src/model.pkl')
    args = parser.parse_args()
    main(args.data, args.out)
