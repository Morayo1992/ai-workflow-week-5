"""A simple Flask API that loads the trained model and transformers and serves predictions.
POST JSON example:
{
  "age": 55,
  "num_prev_adm": 1,
  "length_of_stay": 3,
  "num_conditions": 2,
  "last_glucose": 140.0,
  "systolic_bp": 130.0,
  "med_count": 5,
  "comorbidity_score": 2
}
"""
from flask import Flask, request, jsonify
import joblib
import numpy as np
import traceback
app = Flask(__name__)
# load model and transformers
model = None
scaler = None
imputer = None
try:
    model = joblib.load('src/model.pkl')
    imputer = joblib.load('src/imputer.joblib')
    scaler = joblib.load('src/scaler.joblib')
except Exception as e:
    print('Warning: model or transformers not found. Run training first.', e)
FEATURES = ['age','num_prev_adm','length_of_stay','num_conditions','last_glucose','systolic_bp','med_count','comorbidity_score']
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        # create feature vector in order
        x = [data.get(f, None) for f in FEATURES]
        import numpy as np
        X = np.array(x, dtype=float).reshape(1, -1)
        # impute & scale
        X = imputer.transform(X)
        X = scaler.transform(X)
        pred = model.predict(X)[0]
        proba = float(model.predict_proba(X)[0,1]) if hasattr(model, 'predict_proba') else None
        return jsonify({'prediction': int(pred), 'probability_readmit_30d': proba})
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 400
if __name__ == '__main__':
    app.run(debug=True, port=5000)
