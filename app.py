from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="AgriVision AI | Phase 2",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "database" / "crop_recommendation.csv"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Plus Jakarta Sans', sans-serif; }
.stApp { background: #f7faf8; }
.block-container { padding-top: 2rem; max-width: 1200px; }
.hero { padding: 2rem; border-radius: 20px; color: white;
        background: linear-gradient(120deg,#064e3b,#059669); margin-bottom: 1.5rem; }
.hero h1 { color: white; margin: 0; font-size: 2.2rem; }
.hero p { color: #d1fae5; margin-bottom: 0; }
div[data-testid="stMetric"] { background: white; padding: 1rem;
  border: 1px solid #e2e8f0; border-radius: 14px; }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 🌿 AgriVision AI")
    st.caption("Smart Agriculture · Phase 2")
    page = st.radio(
        "Navigation",
        ["Home", "ML Crop Recommendation", "Dataset Preview", "About"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("Machine Learning powered by scikit-learn")

if page == "Home":
    st.markdown("""
    <div class="hero">
      <h1>AgriVision AI</h1>
      <p>Intelligent crop recommendation using soil nutrients and climate conditions.</p>
    </div>
    """, unsafe_allow_html=True)
    st.subheader("Phase 2 — Machine Learning")
    st.write(
        "This application trains a Random Forest classification pipeline and "
        "uses farmer-entered soil and weather values to estimate a suitable crop."
    )
    if DATA_PATH.exists():
        data = pd.read_csv(DATA_PATH)
        a, b, c = st.columns(3)
        a.metric("Dataset records", f"{len(data):,}")
        b.metric("Crop classes", str(data["label"].nunique()))
        c.metric("Input features", "8")
    st.info("Open **ML Crop Recommendation** in the sidebar to train the model and make a prediction.")
    st.warning(
        "Important: the bundled CSV is synthetic demonstration data. "
        "Its evaluation scores are not evidence of real-world agricultural accuracy."
    )

elif page == "ML Crop Recommendation":
    from modules.sklearn_pipeline import render_sklearn_suitability
    render_sklearn_suitability()

elif page == "Dataset Preview":
    st.title("📊 Dataset Preview")
    st.write("The table below previews the dataset used by the Phase 2 model.")
    if DATA_PATH.exists():
        data = pd.read_csv(DATA_PATH)
        st.caption(f"{len(data):,} rows · {len(data.columns)} columns")
        st.dataframe(data.head(100), use_container_width=True, hide_index=True)
        st.download_button(
            "Download dataset CSV",
            data=DATA_PATH.read_bytes(),
            file_name="crop_recommendation.csv",
            mime="text/csv",
        )
    else:
        st.error("Dataset file is missing. Expected: database/crop_recommendation.csv")

else:
    st.title("ℹ️ About AgriVision AI")
    st.markdown("""
    **Phase 2 technology stack**
    - Streamlit — interactive web application
    - pandas — dataset handling
    - scikit-learn — preprocessing and Random Forest classification
    - joblib — saving and loading the trained model

    **Workflow:** dataset → preprocessing pipeline → model training → evaluation → crop prediction.

    The model confidence is a statistical output, not a guarantee of crop success.
    Use locally validated agronomic data and consult qualified agricultural guidance
    before making field decisions.
    """)
