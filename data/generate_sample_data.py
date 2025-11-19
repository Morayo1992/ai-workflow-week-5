"""Generate a synthetic sample dataset for readmission prediction.
Output: CSV with features and target column 'readmit_30d' (0/1).
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
def main(output_path):
    # Create synthetic classification data
    X, y = make_classification(n_samples=1000, n_features=8, n_informative=5,
                               n_redundant=1, n_clusters_per_class=2, weights=[0.7,0.3],
                               flip_y=0.01, random_state=42)
    cols = ['age','num_prev_adm','length_of_stay','num_conditions','last_glucose','systolic_bp','med_count','comorbidity_score']
    df = pd.DataFrame(X, columns=cols)
    # Simple realistic transforms
    df['age'] = (np.abs(df['age']) * 10 + 30).round().astype(int)
    df['num_prev_adm'] = (np.abs(df['num_prev_adm'])*2).round().astype(int)
    df['length_of_stay'] = (np.abs(df['length_of_stay'])*3 + 2).round().astype(int)
    df['num_conditions'] = (np.abs(df['num_conditions'])*1.5).round().astype(int)
    df['last_glucose'] = (np.abs(df['last_glucose'])*20 + 80).round(1)
    df['systolic_bp'] = (np.abs(df['systolic_bp'])*10 + 110).round(1)
    df['med_count'] = (np.abs(df['med_count'])*2).round().astype(int)
    df['comorbidity_score'] = (np.abs(df['comorbidity_score'])*3).round().astype(int)
    df['readmit_30d'] = y
    df.to_csv(output_path, index=False)
    print(f"Sample data written to {output_path}")
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='data/sample_readmission.csv')
    args = parser.parse_args()
    main(args.out)
