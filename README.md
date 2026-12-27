# AgriVision AI — Phase 2

A Streamlit application for ML-based crop recommendation using a scikit-learn Random Forest pipeline.

## Run locally

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. Open https://share.streamlit.io/ and sign in with GitHub.
3. Select **New app**.
4. Choose repository `muneeb-kahloon/Crop-Yield-Detection-Phase2`.
5. Select branch `main`.
6. Set **Main file path** to `app.py`.
7. Select **Deploy**. Streamlit Cloud installs dependencies from `requirements.txt`.

No API key or `.env` file is required for this Phase 2 app.

## Project files

- `app.py` — Streamlit entry point
- `modules/phase2_model.py` — preprocessing, training, and prediction logic
- `modules/sklearn_pipeline.py` — model training and prediction UI
- `database/crop_recommendation.csv` — bundled demo dataset
- `src/train_sklearn.py` — command-line training script

The app can train its model from the UI. The trained model is saved under `models/`.

## Data limitation

The bundled CSV is synthetic demonstration data. Metrics calculated from it are for demonstrating the ML workflow only and must not be presented as validated real-world agricultural performance. Replace it with properly sourced and field-validated observations for real use.
