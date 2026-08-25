# Agentic AI System for Customer Churn Prediction and Personalised Retention

## What this system does

1. Predicts churn probability with a trained supervised classifier (best of LR, RF, SVM, XGBoost, CatBoost, HistGradientBoosting, soft voting).  
2. Explains the prediction with SHAP feature attributions.  
3. Generates a plain English rationale and personalised retention offer via Gemini (Communication Agent).  
4. Orchestrates Prediction then Communication and shows results on a Streamlit dashboard.

## Setup

```bash
cd churn-agentic-ai
python -m pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_key_here
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-flash-lite-latest
```

## Train models

```bash
python src/models/train.py
```

Artefacts are written to `models/artifacts/`.

## Run the dashboard

```bash
streamlit run src/dashboard/app.py
```

Open http://localhost:8501

## Evaluate

```bash
python src/evaluate/run_evaluation.py
```

Results: `reports/EVALUATION_RESULTS.json` and `reports/EVALUATION_RESULTS.md`

## Tests

```bash
python -m pytest tests/ -q
```

## Project layout

```
churn-agentic-ai/
  data/raw/                 Telco Customer Churn CSV
  data/processed/           EDA outputs
  models/artifacts/         Trained model and preprocessor
  src/data/                 Load, preprocess, EDA
  src/models/               Train, SHAP, predict service
  src/agents/               Prediction, Communication, Orchestrator
  src/dashboard/            Streamlit UI
  src/evaluate/             Metrics, rubric, latency
  docs/                     Architecture and figures
  reports/                  Progress and evaluation reports
```

## Proposal alignment

| Objective | Status |
|-----------|--------|
| Dataset + preprocessing + SMOTE on train | Done |
| Compare multiple classifiers + select best | Done |
| SHAP local explanations | Done |
| Three agent design (Prediction, Communication, Orchestrator) | Done |
| Gemini grounded generation | Done |
| Streamlit dashboard end to end | Done |
| Evaluation (metrics, rubric, latency) | Done |

## Notes

- The public Telco churn table is strongly imbalanced. Held out F1 near 0.61 with ROC AUC about 0.82 is typical; the proposal F1 target of 0.80 is ambitious and is reported honestly in `models/artifacts/training_summary.json`.
- Mean end to end latency with Gemini Flash Lite is typically under 3 seconds on a normal connection.
- Generative quality rubric on 20 samples meets the ≥ 4/5 target in the evaluation script.
