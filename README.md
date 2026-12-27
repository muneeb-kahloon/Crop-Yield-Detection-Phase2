# AgriVision AI — Phase 1 + Phase 2

Combined Streamlit application integrating the core Phase 1 smart-agriculture tools with the Phase 2 scikit-learn crop recommendation workflow.

## Run locally

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Community Cloud

- Repository: `muneeb-kahloon/Crop-Yield-Detection-Phase2`
- Branch: `main`
- Main file: `app.py`
- Dependencies: `requirements.txt`

No API key is needed for the core app. Optional live weather requires an `OPENWEATHER_API_KEY` value in Streamlit Secrets. Without it, weather advice uses manually entered values.

## Included Phase 1 modules

- EDA and agronomic database dashboard
- Crop suitability guidance
- Soil pH and fertilizer guidance
- Weather and climate advisory
- Rule-based farming assistant
- Disease metadata

**Disease image prediction is not enabled in this build:** the original TensorFlow `.h5` model asset is not included. It requires that model file plus a compatible TensorFlow runtime and deployment testing.

## Phase 2

- scikit-learn preprocessing pipeline and Random Forest classifier
- Train/retrain from the Streamlit interface
- Manual crop prediction and class-score ranking
- Held-out evaluation metrics

The app creates `models/crop_sklearn_pipeline.joblib` and `database/sklearn_metrics.json` when training is run. Streamlit Cloud's filesystem is ephemeral, so retrain after a fresh deployment/restart if the model file is missing.

## Data note

The bundled `database/crop_recommendation.csv` is synthetic demonstration data. Accuracy and F1 scores are demonstration metrics only, not validated agricultural performance. Do not use them as field-validated recommendations.
