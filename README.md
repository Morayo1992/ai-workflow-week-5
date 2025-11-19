# AI Development Workflow - Example Repository

This repository contains example code and scripts that follow the AI Development Workflow
outlined in the assignment: data generation, preprocessing, model training, evaluation,
and a simple Flask API for serving predictions.

## Structure
- `data/` - scripts to generate sample data
- `src/` - preprocessing, training, and API source code
- `notebooks/` - example notebook (placeholder)
- `requirements.txt` - Python dependencies
- `README.md` - this file

## Quick start (local)
1. Create and activate a Python virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate   # Linux / macOS
   venv\Scripts\activate    # Windows (PowerShell)
   ```
2. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```
3. Generate sample data and train model:
   ```bash
   python data/generate_sample_data.py --out data/sample_readmission.csv
   python src/train_model.py --data data/sample_readmission.csv --out src/model.pkl
   ```
4. Run the API:
   ```bash
   export FLASK_APP=src.app
   flask run --port 5000
   ```
   Then POST JSON to `http://127.0.0.1:5000/predict`

## Pushing to GitHub
```bash
git init
git add .
git commit -m "Initial commit: AI workflow example"
gh repo create <your-repo-name> --public --source=. --remote=origin
git push -u origin main
```
(Or create a repo via GitHub UI and follow the instructions to push.)
