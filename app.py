from pathlib import Path
import json
import streamlit as st
import pandas as pd
from modules.plantvillage_pipeline import (
    PROCESSED_ROOT, extract_dataset_zip, locate_raw_dataset, predict_leaf_image,
    run_etl_and_eda, train_mobilenetv2
)

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="AgriVision AI | Phase 1 + Phase 2", page_icon="🌿", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {font-family:'Plus Jakarta Sans',sans-serif}
.stApp {background:#f7faf8}
.block-container {max-width:1250px;padding-top:1.5rem}
.hero {padding:2rem;border-radius:20px;color:white;background:linear-gradient(120deg,#064e3b,#059669);margin-bottom:1.2rem}
.hero h1 {color:white;margin:0;font-size:2.2rem}
.hero p {color:#d1fae5;margin:.5rem 0 0}
div[data-testid="stMetric"] {background:white;padding:1rem;border:1px solid #e2e8f0;border-radius:14px}
</style>
""", unsafe_allow_html=True)

if "page" not in st.session_state: st.session_state.page = "Home"
if "etl_complete" not in st.session_state: st.session_state.etl_complete = (PROCESSED_ROOT / "PlantVillage").exists()

def go(page):
    st.session_state.page = page
    st.rerun()

with st.sidebar:
    st.markdown("## 🌿 AgriVision AI")
    st.caption("PlantVillage image-classification workflow")
    st.divider()
    if st.button("🏠 Home", use_container_width=True): go("Home")
    if st.button("1️⃣ Phase 1 — ETL & EDA", use_container_width=True): go("Phase 1")
    if st.button("2️⃣ Phase 2 — Train & Predict", use_container_width=True): go("Phase 2")
    st.divider()
    st.caption("Run Phase 1 before Phase 2")

page = st.session_state.page
if page == "Home":
    st.markdown('<div class="hero"><h1>AgriVision AI</h1><p>PlantVillage data processing, exploratory analysis and deep-learning disease classification.</p></div>', unsafe_allow_html=True)
    st.subheader("Project workflow")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### 🌱 Phase 1 — ETL & EDA")
        st.write("Upload PlantVillage, verify images, prepare a clean dataset and generate class-distribution analysis.")
        if st.button("▶ Run Phase 1", type="primary", use_container_width=True): go("Phase 1")
    with c2:
        st.markdown("### 🧠 Phase 2 — Model & Prediction")
        st.write("Train MobileNetV2 on Phase 1 cleaned images, review training curves and classify a leaf image.")
        if st.button("▶ Run Phase 2", type="primary", use_container_width=True): go("Phase 2")
    st.divider()
    st.info("Required sequence: upload dataset → Phase 1 ETL & EDA → Phase 2 training → image prediction.")
    if st.session_state.etl_complete: st.success("A processed PlantVillage dataset is available in this app runtime.")
    else: st.warning("Phase 1 has not been completed in this app runtime.")

elif page == "Phase 1":
    st.title("🌱 Phase 1 — PlantVillage ETL & EDA")
    st.write("This follows the original image-folder approach: each class folder represents a crop/disease category.")
    st.markdown("#### Step 1 — Provide the PlantVillage dataset")
    st.write("Phase 1 folder method (preferred): place the extracted dataset at data/raw/PlantVillage/<class_name>/<images>. The original fallback data/raw/<class_name>/<images> is also supported. On Streamlit Cloud, use the ZIP uploader below as an additional way to provide the same folder-based dataset.")
    uploaded = st.file_uploader("PlantVillage dataset (.zip)", type=["zip"])
    if uploaded is not None and st.button("Extract dataset", type="primary"):
        try:
            with st.spinner("Extracting and checking dataset structure..."):
                source = extract_dataset_zip(uploaded)
            st.session_state.dataset_source = str(source)
            st.success("Dataset extracted. Class folders were detected.")
        except Exception as exc: st.error(f"Dataset extraction failed: {exc}")
    source = st.session_state.get("dataset_source", "")
    if not source:
        try: source = str(locate_raw_dataset())
        except Exception: source = ""
    if source: st.caption("Dataset source: " + source)
    else: st.warning("No dataset detected. Upload the ZIP above or add it under data/raw/PlantVillage.")
    st.markdown("#### Step 2 — Verify, clean and analyse")
    if st.button("Run Phase 1: ETL + EDA", type="primary", disabled=not bool(source)):
        try:
            with st.spinner("Verifying images, copying valid files and generating EDA outputs..."):
                report = run_etl_and_eda(Path(source))
            st.session_state.etl_complete = True
            st.session_state.etl_report = report
            st.success("Phase 1 completed successfully.")
        except Exception as exc: st.error(f"Phase 1 failed: {exc}")
    report = st.session_state.get("etl_report")
    report_path = ROOT / "database" / "etl_eda_report.json"
    if report is None and report_path.exists():
        try: report = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception: report = None
    if report:
        a, b, c = st.columns(3)
        a.metric("Valid images", f'{report["valid_images"]:,}')
        b.metric("Classes", report["classes"])
        c.metric("Corrupted images skipped", report["corrupted_images"])
        chart = PROCESSED_ROOT / "class_distribution.png"
        grid = PROCESSED_ROOT / "sample_images_grid.png"
        if chart.exists():
            st.image(str(chart), caption="PlantVillage class distribution", use_container_width=True)
        else:
            st.bar_chart(pd.read_csv(PROCESSED_ROOT / "class_distribution.csv").set_index("Class_Name")["Image_Count"])
        if grid.exists():
            st.image(str(grid), caption="Sample images by class", use_container_width=True)
        else:
            st.info("Sample-image grid is unavailable in this runtime; the cleaned images are still ready for training.")
        csv = PROCESSED_ROOT / "class_distribution.csv"
        if csv.exists():
            st.dataframe(pd.read_csv(csv), use_container_width=True, hide_index=True)
            st.download_button("Download class distribution CSV", csv.read_bytes(), "class_distribution.csv", "text/csv")

elif page == "Phase 2":
    st.title("🧠 Phase 2 — MobileNetV2 Training & Prediction")
    processed = PROCESSED_ROOT / "PlantVillage"
    if not processed.exists():
        st.warning("Complete Phase 1 ETL & EDA first. Phase 2 uses only the cleaned Phase 1 dataset.")
        if st.button("Go to Phase 1", type="primary"): go("Phase 1")
    else:
        st.success("Phase 1 cleaned image dataset detected.")
        st.markdown("#### Step 1 — Train the model")
        epochs = st.slider("Training epochs", 1, 15, 5)
        batch = st.select_slider("Batch size", options=[8, 16, 32], value=16)
        if st.button("Train MobileNetV2 model", type="primary"):
            try:
                with st.spinner("Training MobileNetV2. This can take several minutes..."):
                    metrics = train_mobilenetv2(epochs=epochs, batch_size=batch)
                st.session_state.model_metrics = metrics
                st.success("Model training completed and saved.")
            except Exception as exc: st.error(f"Model training failed: {exc}")
        metrics = st.session_state.get("model_metrics")
        metrics_path = ROOT / "database" / "image_model_metrics.json"
        if metrics is None and metrics_path.exists():
            try: metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            except Exception: metrics = None
        if metrics:
            a, b = st.columns(2)
            a.metric("Training accuracy", f'{metrics["final_training_accuracy"]:.2%}')
            b.metric("Validation accuracy", f'{metrics["final_validation_accuracy"]:.2%}')
            curve_value = metrics.get("training_curves")
            curve = Path(curve_value) if curve_value else None
            if curve is not None and curve.exists():
                st.image(str(curve), caption="Training and validation curves", use_container_width=True)
            elif metrics.get("history"):
                history = metrics["history"]
                accuracy_data = pd.DataFrame({
                    "Training accuracy": history.get("accuracy", []),
                    "Validation accuracy": history.get("val_accuracy", [])
                }, index=range(1, len(history.get("accuracy", [])) + 1))
                loss_data = pd.DataFrame({
                    "Training loss": history.get("loss", []),
                    "Validation loss": history.get("val_loss", [])
                }, index=range(1, len(history.get("loss", [])) + 1))
                st.caption("Accuracy by epoch")
                st.line_chart(accuracy_data)
                st.caption("Loss by epoch")
                st.line_chart(loss_data)
            st.caption("Validation accuracy is not a guarantee of real-world disease-diagnosis accuracy.")
        st.divider()
        st.markdown("#### Step 2 — Predict a leaf image")
        uploaded_image = st.file_uploader("Upload a leaf image", type=["jpg", "jpeg", "png", "webp"], key="prediction_image")
        if uploaded_image is not None:
            st.image(uploaded_image, caption="Uploaded leaf image", width=300)
            if st.button("Predict crop / disease class", type="primary"):
                try:
                    uploaded_image.seek(0)
                    with st.spinner("Analysing image..."): results = predict_leaf_image(uploaded_image)
                    st.success("Predicted class: " + results[0]["class"])
                    st.metric("Model confidence", f'{results[0]["confidence"]:.2%}')
                    st.dataframe(pd.DataFrame([{"Class": x["class"], "Confidence": f'{x["confidence"]:.2%}'} for x in results]), use_container_width=True, hide_index=True)
                except Exception as exc: st.error(f"Prediction failed: {exc}")

st.sidebar.caption("AgriVision AI · Original PlantVillage workflow")
