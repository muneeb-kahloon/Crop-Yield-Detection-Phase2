# AgriVision AI — Phase 1 + Phase 2

Integrated Streamlit application following the original PlantVillage image-classification workflow.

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

## Important limitations

- PlantVillage labels are dataset categories; predictions are not a substitute for expert plant pathology diagnosis.
- Validation accuracy is based on a random validation split and is not field-validated performance.
- This workflow classifies crop/disease image categories; it does not estimate agricultural yield.
