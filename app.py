from pathlib import Path
import json
import os
import streamlit as st
import pandas as pd

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

st.set_page_config(page_title="AgriVision AI | Phase 1 + Phase 2", page_icon="🌿", layout="wide")
DATA_PATH = ROOT / "database" / "crop_recommendation.csv"
AGRONOMIC_PATH = ROOT / "database" / "crop_agronomic_db.json"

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

def go(page):
    st.session_state["page"] = page
    st.rerun()

if "page" not in st.session_state:
    st.session_state.page = "Home"

with st.sidebar:
    st.markdown("## 🌿 AgriVision AI")
    st.caption("Integrated Smart Agriculture")
    st.divider()
    if st.button("🏠 Home", use_container_width=True): go("Home")
    st.markdown("**PHASE 1 — AGRICULTURE TOOLS**")
    for label, key in [
        ("📊 EDA & Data Pipeline","Phase 1 · EDA"),
        ("🌾 Crop Suitability","Phase 1 · Crop Suitability"),
        ("🧪 Soil & Fertilizer","Phase 1 · Soil & Fertilizer"),
        ("🌤️ Weather Advisory","Phase 1 · Weather"),
        ("🤖 Farming Assistant","Phase 1 · Assistant"),
        ("🌿 Disease Detection","Phase 1 · Disease Detection"),
    ]:
        if st.button(label, use_container_width=True): go(key)
    st.divider()
    st.markdown("**PHASE 2 — MACHINE LEARNING**")
    if st.button("🤖 ML Crop Recommendation", use_container_width=True): go("Phase 2 · ML")
    if st.button("📁 Dataset Preview", use_container_width=True): go("Dataset")
    st.divider()
    st.caption("Phase 1 + Phase 2 integrated build")

page=st.session_state.page

if page=="Home":
    st.markdown('<div class="hero"><h1>AgriVision AI</h1><p>One platform. Two development phases. Smart agricultural decision support.</p></div>',unsafe_allow_html=True)
    st.subheader("Choose a project phase")
    c1,c2=st.columns(2)
    with c1:
        st.markdown("### 🌱 Phase 1 — Smart Agriculture")
        st.write("Explore the original agriculture modules: EDA dashboard, crop suitability, soil and fertilizer guidance, weather advisory, and farming assistant.")
        if st.button("▶ Run Phase 1",type="primary",use_container_width=True): go("Phase 1 · EDA")
    with c2:
        st.markdown("### 🧠 Phase 2 — Machine Learning")
        st.write("Train a scikit-learn Random Forest model, review evaluation metrics, and predict a crop from soil and climate inputs.")
        if st.button("▶ Run Phase 2",type="primary",use_container_width=True): go("Phase 2 · ML")
    st.divider()
    if DATA_PATH.exists():
        df=pd.read_csv(DATA_PATH)
        a,b,c=st.columns(3)
        a.metric("Dataset records",f"{len(df):,}")
        b.metric("Crop classes",str(df["label"].nunique()) if "label" in df else "—")
        c.metric("Dataset features",str(len(df.columns)-1))
    st.warning("The bundled crop recommendation CSV is synthetic demonstration data. Model scores from it are not proof of real-world farming accuracy.")
    st.info("Disease-image prediction is shown as a separate Phase 1 module, but requires the original TensorFlow model file. That large model asset is not bundled in this deployment build.")

elif page=="Phase 1 · EDA":
    from modules.eda_pipeline import render_eda_dashboard
    st.title("📊 Phase 1 — EDA & Data Pipeline")
    st.write("Explore the agronomic reference database and its visual summaries.")
    render_eda_dashboard()

elif page=="Phase 1 · Crop Suitability":
    from modules.crop_suitability import rank_crop_suitability
    st.title("🌾 Phase 1 — Crop Suitability Guidance")
    with st.form("phase1_suitability_form"):
        x,y,z=st.columns(3)
        ph=x.number_input("Soil pH",0.0,14.0,6.5,step=0.1)
        soil=y.selectbox("Soil texture",["Sandy","Loam","Clay Loam","Sandy Loam","Heavy Clay","Silt Loam"])
        water=z.selectbox("Water availability",["Low","Medium","High"])
        submitted=st.form_submit_button("Find suitable crops",type="primary")
    if submitted:
        try:
            results=rank_crop_suitability(ph,soil,water)
            st.dataframe(pd.DataFrame([{"Crop":r["crop"],"Suitability score":r["score"],"Status":r["status"],"pH range":r["optimal_ph"]} for r in results]),use_container_width=True,hide_index=True)
            for item in results[:5]:
                with st.expander(f'{item["crop"]} — {item["status"]} ({item["score"]}/100)'):
                    st.write(item.get("description",""))
                    for reason in item.get("reasons",[]): st.success(reason)
                    for warning in item.get("warnings",[]): st.warning(warning)
        except Exception as exc: st.error(f"Could not calculate crop suitability: {exc}")

elif page=="Phase 1 · Soil & Fertilizer":
    from modules.soil_fertilizer import evaluate_soil_and_fertilizer
    st.title("🧪 Phase 1 — Soil Health & Fertilizer Guidance")
    try:
        crops=sorted(json.loads(AGRONOMIC_PATH.read_text(encoding="utf-8")).keys())
    except Exception: crops=[]
    if not crops:
        st.error("Agronomic database is missing or unreadable.")
    else:
        with st.form("soil_fertilizer_form"):
            a,b,c=st.columns(3)
            crop=a.selectbox("Crop",crops)
            ph=b.number_input("Soil pH",0.0,14.0,6.5,step=0.1)
            texture=c.selectbox("Soil texture",["Sandy","Loam","Clay Loam","Sandy Loam","Heavy Clay","Silt Loam"])
            n=a.number_input("Nitrogen (mg/kg)",0.0,1000.0,100.0)
            p=b.number_input("Phosphorus (mg/kg)",0.0,1000.0,20.0)
            k=c.number_input("Potassium (mg/kg)",0.0,1000.0,100.0)
            submitted=st.form_submit_button("Analyse soil",type="primary")
        if submitted:
            try:
                result=evaluate_soil_and_fertilizer(crop,ph,texture,n,p,k)
                st.metric("pH status",result.get("ph_status","—"))
                st.write(result.get("ph_analysis",""))
                if result.get("ph_remedy"): st.info(str(result["ph_remedy"]))
                st.subheader("Fertilizer recommendations")
                for rec in result.get("fertilizer_recommendations",[]):
                    st.markdown(f'**{rec["fertilizer"]}**')
                    st.write(rec.get("reason",""))
                    st.caption(rec.get("application",""))
                for note in result.get("general_management",[]): st.success(note)
            except Exception as exc: st.error(f"Analysis failed: {exc}")

elif page=="Phase 1 · Weather":
    from modules.weather_advisory import generate_weather_advisory, fetch_live_weather
    st.title("🌤️ Phase 1 — Weather & Climate Advisory")
    st.write("Use manual weather values, or connect an OpenWeather API key through Streamlit Secrets for live readings.")
    with st.form("weather_form"):
        city=st.text_input("City for live weather", "Lahore")
        a,b,c=st.columns(3)
        temp=a.number_input("Temperature (°C)",-20.0,60.0,27.0)
        humidity=b.number_input("Humidity (%)",0.0,100.0,60.0)
        moisture=c.selectbox("Soil moisture",["Low","Normal","Optimal"])
        submitted=st.form_submit_button("Generate advisory",type="primary")
    if submitted:
        live=None
        try:
            api_key = st.secrets.get("OPENWEATHER_API_KEY", "")
        except Exception:
            api_key = ""
        api_key = api_key or os.getenv("OPENWEATHER_API_KEY", "")
        if api_key:
            live=fetch_live_weather(city,api_key)
            if not live.get("success"): st.warning("Live weather could not be retrieved; using your manual values.")
        if not live: live={"temperature":temp,"humidity":humidity}
        st.subheader("Weather summary")
        st.write({"Temperature °C":live.get("temperature"),"Humidity %":live.get("humidity"),"Source":"Live API" if api_key and live.get("success") else "Manual input"})
        for advice in generate_weather_advisory(live_weather=live,soil_moisture=moisture): st.info(advice)

elif page=="Phase 1 · Assistant":
    from modules.smart_assistant import process_assistant_query
    st.title("🤖 Phase 1 — AI Farming Assistant")
    query=st.text_input("Ask a question about crops, soil, fertilizer, disease, or weather")
    if st.button("Get guidance",type="primary",disabled=not query.strip()):
        result=process_assistant_query(query)
        st.success(result["intent"])
        st.write(result["response"])
        st.info(result["action_advice"])

elif page=="Phase 1 · Disease Detection":
    st.title("🌿 Phase 1 — Crop Disease Detection")
    st.warning("The Phase 1 source uses a TensorFlow image model (.h5). The model binary is not included in this combined deployment package, so image prediction is not enabled here.")
    st.write("The disease information database and class-index metadata have been copied. To enable this module, the trained model file and compatible TensorFlow runtime must also be added and tested.")

elif page=="Phase 2 · ML":
    from modules.sklearn_pipeline import render_sklearn_suitability
    render_sklearn_suitability()

elif page=="Dataset":
    st.title("📁 Crop Recommendation Dataset")
    if DATA_PATH.exists():
        df=pd.read_csv(DATA_PATH)
        st.caption(f"{len(df):,} rows · {len(df.columns)} columns")
        st.dataframe(df.head(150),use_container_width=True,hide_index=True)
        st.download_button("Download CSV",DATA_PATH.read_bytes(),"crop_recommendation.csv","text/csv")
    else: st.error("Dataset is missing: database/crop_recommendation.csv")

st.sidebar.caption("AgriVision AI · Phase 1 + Phase 2")
