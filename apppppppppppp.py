# ======================================================
# 🧬 VOC-BASED CANCER DETECTION SYSTEM
# Hybrid Model: Random Forest → SVM
# ======================================================

import streamlit as st
import pandas as pd
import numpy as np
import os
from io import BytesIO

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4

# ======================================================
# 🎨 GLOBAL UI STYLE (HIGH CONTRAST + FIXED WARNING TEXT)
# ======================================================
st.set_page_config(page_title="VOC Cancer Detection", layout="centered")

st.markdown("""
<style>

/* ---------- GLOBAL ---------- */
.stApp {
    background-color: #f1f5f9;
    color: #0f172a;
}

/* ---------- LOGIN INPUTS ---------- */
input {
    background-color: #ffffff !important;
    color: #020617 !important;
    border-radius: 8px !important;
    border: 2px solid #2563eb !important;
}

label {
    color: #020617 !important;
    font-weight: 600;
}

/* ---------- BUTTON ---------- */
div.stButton > button {
    background: linear-gradient(90deg, #2563eb, #1d4ed8);
    color: #ffffff !important;
    border-radius: 10px;
    height: 3em;
    font-size: 16px;
    font-weight: bold;
    border: none;
    width: 100%;
}

div.stButton > button:hover {
    background: linear-gradient(90deg, #1d4ed8, #1e40af);
}

/* ---------- HEADER ---------- */
.header-box {
    background: linear-gradient(90deg, #020617, #1e293b);
    padding: 30px;
    border-radius: 18px;
    color: #ffffff;
    text-align: center;
    box-shadow: 0px 12px 30px rgba(0,0,0,0.25);
}

/* ---------- FIX YELLOW WARNING ---------- */
div[data-testid="stAlert"] {
    background-color: #fff3cd !important;
    color: #000000 !important;
    border-radius: 10px;
}

div[data-testid="stAlert"] p {
    color: #000000 !important;
    font-weight: 600;
}

/* ---------- SUCCESS MESSAGE ---------- */
div[data-testid="stNotification"] {
    background-color: #dcfce7 !important;
    color: #065f46 !important;
}

/* ---------- SELECTBOX ---------- */
div[data-baseweb="select"] > div {
    background-color: #ffffff !important;
    color: #020617 !important;
    border-radius: 10px;
    border: 2px solid #2563eb;
}

/* ---------- RESULT CARDS ---------- */
.card {
    background-color: #ffffff;
    color: #020617;
    padding: 24px;
    border-radius: 16px;
    box-shadow: 0px 10px 25px rgba(0,0,0,0.15);
    margin-top: 25px;
    font-size: 16px;
}

.healthy {
    border-left: 10px solid #16a34a;
}

.cancer {
    border-left: 10px solid #dc2626;
}

</style>
""", unsafe_allow_html=True)

# ======================================================
# 🔐 LOGIN SYSTEM
# ======================================================
def login():
    st.markdown("## 🔐 Secure Login")
    st.markdown("Please enter your credentials to continue")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if username == "admin" and password == "admin123":
            st.session_state.logged_in = True
        else:
            st.error("❌ Invalid username or password")

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:
    login()
    st.stop()

# ======================================================
# 🧬 HEADER
# ======================================================
st.markdown("""
<div class="header-box">
    <h1>🧬 VOC-Based Cancer Detection</h1>
    <h3>Hybrid Machine Learning Model (RF → SVM)</h3>
    <p>Breath Analysis using Volatile Organic Compound (VOC) Sensor Patterns</p>
</div>
""", unsafe_allow_html=True)

st.warning(
    "⚠️ This system is for academic and research purposes only. "
    "It does NOT provide a clinical diagnosis."
)

# ======================================================
# 📂 LOAD DATA
# ======================================================
DATA_DIR = "data"

df_voc = pd.read_csv(os.path.join(DATA_DIR, "voc_readings_balanced.csv"))
df_labels = pd.read_csv(os.path.join(DATA_DIR, "voc_labels_balanced.csv"))
df = pd.merge(df_voc, df_labels, on="Sample_ID")

feature_cols = [c for c in df.columns if c not in ["Sample_ID", "Class"]]

# ======================================================
# 🧠 TRAIN MODEL (CACHED)
# ======================================================
@st.cache_resource
def train_model():
    X = df[feature_cols].values
    y = df["Class"].values

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    pca = PCA(n_components=3)
    X_train_pca = pca.fit_transform(X_train_scaled)

    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train_pca, y_train)
    rf_proba = rf.predict_proba(X_train_pca)

    svm = SVC(kernel="rbf", probability=True, random_state=42)
    svm.fit(np.hstack([X_train_pca, rf_proba]), y_train)

    return scaler, pca, rf, svm

scaler, pca, rf, svm = train_model()
st.success("✅ Hybrid RF → SVM model trained successfully")

# ======================================================
# 🆔 SAMPLE ID SELECTION
# ======================================================
sample_id = st.selectbox(
    "Select Patient Sample ID",
    sorted(df["Sample_ID"].unique())
)

# ======================================================
# 📄 PDF REPORT FUNCTION
# ======================================================
def generate_pdf(sample_id, pred, confidence, advice, diet):
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("<b>VOC-Based Cancer Detection Report</b>", styles["Title"]))
    story.append(Spacer(1, 12))

    story.append(Paragraph(f"<b>Sample ID:</b> {sample_id}", styles["Normal"]))
    story.append(Paragraph(f"<b>Prediction:</b> {pred}", styles["Normal"]))
    story.append(Paragraph(f"<b>Confidence:</b> {confidence:.2f}%", styles["Normal"]))
    story.append(Spacer(1, 12))

    story.append(Paragraph("<b>Medical Recommendation:</b>", styles["Heading2"]))
    story.append(Paragraph(advice, styles["Normal"]))
    story.append(Spacer(1, 12))

    story.append(Paragraph("<b>Dietary Guidance:</b>", styles["Heading2"]))
    story.append(Paragraph(diet, styles["Normal"]))
    story.append(Spacer(1, 20))

    story.append(Paragraph(
        "⚠️ This report is generated by an AI system for academic purposes only "
        "and does not replace professional medical diagnosis.",
        styles["Italic"]
    ))

    doc.build(story)
    buffer.seek(0)
    return buffer

# ======================================================
# 🔮 PREDICTION
# ======================================================
if st.button("Predict Cancer Status"):

    row = df[df["Sample_ID"] == sample_id]
    X = row[feature_cols].values

    X_scaled = scaler.transform(X)
    X_pca = pca.transform(X_scaled)
    rf_p = rf.predict_proba(X_pca)
    svm_in = np.hstack([X_pca, rf_p])

    pred = svm.predict(svm_in)[0]
    confidence = np.max(svm.predict_proba(svm_in)) * 100

    if pred == "Lung Cancer":
        advice = "Consult a Pulmonologist or Medical Oncologist. CT/PET scan and biopsy recommended."
        diet = "High-protein foods, green leafy vegetables, citrus fruits. Avoid smoking and alcohol."
        css = "cancer"
        title = "🫁 Lung Cancer Detected"

    elif pred == "Liver Cancer":
        advice = "Consult a Hepatologist. LFT, AFP tests, Ultrasound/MRI advised."
        diet = "Low-fat foods, boiled vegetables, fruits like apple and papaya. Avoid alcohol."
        css = "cancer"
        title = "🧬 Liver Cancer Detected"

    else:
        advice = "Maintain a healthy lifestyle and undergo regular health checkups."
        diet = "Balanced diet, fruits, vegetables, whole grains, and adequate hydration."
        css = "healthy"
        title = "✅ Healthy"

    st.markdown(f"""
    <div class="card {css}">
        <h2>{title}</h2>
        <h4>Confidence: {confidence:.2f}%</h4>
        <hr>
        <b>Medical Advice:</b><br>{advice}<br><br>
        <b>Diet Recommendation:</b><br>{diet}
    </div>
    """, unsafe_allow_html=True)

    pdf = generate_pdf(sample_id, pred, confidence, advice, diet)

    st.download_button(
        label="📥 Download Patient Report (PDF)",
        data=pdf,
        file_name=f"Patient_Report_{sample_id}.pdf",
        mime="application/pdf"
    )

    st.markdown("""
    <hr>
    <p style="text-align:center; color:gray; font-size:13px;">
    ⚠️ Educational use only. Not a clinical diagnosis.
    </p>
    """, unsafe_allow_html=True)
