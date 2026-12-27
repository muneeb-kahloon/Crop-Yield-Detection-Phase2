# AgriVision AI — Phase 1 + Phase 2

Integrated Streamlit application that keeps the original Phase 1 AgriVision AI modules and interface, then adds Phase 1 dataset ETL plus Phase 2 training and prediction.

## Preserved Phase 1 application

The original Phase 1 navigation and features are retained: Dashboard Overview, AI Farming Assistant, Crop Disease Detection, Soil pH & Health Analysis, Fertilizer Recommendations, Climate & Weather Advice, Crop Suitability Guidance, About Project, and EDA & Data Pipeline. The original `modules/` backends, JSON databases, class mapping, and Phase 1 dataset verification/cleaning/training scripts are included in this repository.

The original Phase 1 disease-classification model is kept in the source repository to avoid duplicating a large binary file. If it is not present locally in `models/crop_disease_model.h5`, the disease module downloads that exact public model artifact on first use and verifies its Git blob SHA before loading it. This requires an internet connection the first time the disease-detection feature is opened.

## Workflow

1. **Phase 1 — ETL & EDA**
   - **Data source:** The user supplies the PlantVillage leaf-image dataset. It is not automatically downloaded by the app and is not bundled in this repository.
   - Local folder layout: `data/raw/PlantVillage/<class_name>/<image files>` (also accepts `data/raw/<class_name>/<image files>`).
   - On Streamlit Cloud, upload a ZIP containing the class folders; it is extracted under `data/raw/uploaded_dataset`.
   - Verify images, skip corrupted/unreadable files, and convert valid images to RGB JPEG.
   - Copy valid images into `data/processed/PlantVillage/<class_name>` without deleting originals.
   - Generate `data/processed/class_distribution.csv` and `database/etl_eda_report.json`. Charts are displayed by the Streamlit interface.
   - No API key or input CSV is needed for ETL; the CSV is generated as an output.

2. **Phase 2 — Training**
   - Train a MobileNetV2 transfer-learning classifier using only Phase 1 cleaned images.
   - The MobileNetV2 feature extractor starts with ImageNet weights and is frozen; a new classification head is trained for PlantVillage classes.
   - Save the model to models/plantvillage_mobilenetv2.keras and class labels to database/class_indices.json.

3. **Prediction**
   - Upload a leaf image and view the predicted class, confidence and top-five classes.

## Run locally (Windows PowerShell)

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    streamlit run app.py

## Streamlit Community Cloud

- Repository: muneeb-kahloon/Crop-Yield-Detection-Phase2
- Branch: main
- Main file: app.py
- Dependencies: requirements.txt

No API key is required for ETL, EDA, model training or image prediction. MobileNetV2 downloads public pretrained ImageNet weights when training starts; this does not require an API key.

## Dataset and deployment notes

The PlantVillage dataset is not bundled because it can be large. Upload a ZIP through Phase 1. Its extracted structure must contain class folders with images inside. For local runs, extract it under data/raw/PlantVillage.

Streamlit Community Cloud has resource, upload-size and temporary-filesystem limits. Large datasets or long CPU training jobs may exceed those limits. Files created during a Cloud session are not durable across restarts. For large-scale training, run ETL/training locally and deploy with the trained model artifact or use suitable external storage/compute.

## Optional OpenWeather API key

Only the live weather feature requires an OpenWeather API key. ETL, EDA, image-model training, and image prediction do not require one.

For local use, add this to a local `.env` file (do not commit it):

```env
OPENWEATHER_API_KEY=your_key_here
```

For Streamlit Community Cloud, open **App settings → Secrets** and add:

```toml
OPENWEATHER_API_KEY = "your_key_here"
```

The weather module also accepts the legacy key name `OPEN_WEATHER_API_KEY`.

## Important limitations

- PlantVillage labels are dataset categories; predictions are not a substitute for expert plant pathology diagnosis.
- Validation accuracy is based on a random validation split and is not field-validated performance.
- This workflow classifies crop/disease image categories; it does not estimate agricultural yield.

## Original Phase 1 application and files

The original AgriVision AI Phase 1 modules and their supporting files are included alongside the Phase 2 PlantVillage workflow. The original dashboard features remain available in the navigation, including the farming assistant, disease detection, soil analysis, fertilizer guidance, weather advice, crop suitability and EDA dashboard.

The original Phase 1 scripts are preserved under `src/`:
- `01_verify_dataset.py` — checks dataset folders and image files.
- `02_eda_and_cleaning.py` — performs the original EDA and cleaning workflow.
- `03_train_model.py` — trains the original MobileNetV2 disease classifier.
- `generate_dataset.py` and `train_sklearn.py` — original tabular-data generation and scikit-learn training scripts.

The original helper scripts, Phase 1 metrics and scikit-learn model artifact are also included. The original trained disease model (`models/crop_disease_model.h5`, approximately 13 MB) remains in the Phase 1 source repository to avoid duplicating a large binary file. If it is not present locally, the Phase 1 disease-detection module downloads it from the original public repository on first use and caches it in `models/`.

## Runtime compatibility

TensorFlow CPU 2.18.1 is configured for Python 3.11.x. The `.python-version` and `runtime.txt` files document the intended runtime, but Streamlit Community Cloud selects the Python version when the app is deployed; these repository files do not override an already-deployed app's Python setting. The earlier logs show that this app was deployed with Python 3.14.11, which cannot install TensorFlow CPU 2.18.1.

## Required Streamlit Cloud runtime setting

The existing Cloud app was deployed with Python 3.14.11. Community Cloud does not let you change an app's Python version in place. To correct it, note your current app URL, repository/branch/main file, and any Secrets; delete the existing app from the Streamlit Cloud dashboard, then redeploy the same repository, branch `main`, and entrypoint `app.py`. In **Advanced settings**, select **Python 3.11** and re-enter your Secrets before deploying. Keep `tensorflow-cpu==2.18.1` in `requirements.txt`. See the [official Streamlit Python upgrade instructions](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/upgrade-python).
