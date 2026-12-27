# Phase 2 integration notes

1. Copy the Phase 1 repository contents into this Phase 2 repository first.
2. Keep the Phase 1 database files and modules. The Phase 2 training code expects:
   database/crop_recommendation.csv
3. Add the files in this package at their matching paths:
   - modules/phase2_model.py
   - modules/sklearn_pipeline.py (replace the Phase 1 version)
   - src/train_sklearn.py (replace the Phase 1 version)
4. Add scikit-learn and joblib to the existing requirements.txt.
5. In app.py, keep the existing Crop Suitability Guidance navigation route that calls
   render_sklearn_suitability(). Remove the accidental adjacent string after
   "ℹ️ About Project" in nav_items; the About page already renders the EDA dashboard.
6. Train with: python src/train_sklearn.py
7. Run with: streamlit run app.py

Important: Phase 1 includes a generated/synthetic crop CSV. Model metrics from that CSV
are demonstration metrics only and must not be presented as real-world accuracy.
