from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors as rl_colors
from reportlab.lib.units import inch
from io import BytesIO
from datetime import datetime
import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import os

# =====================================
# PAGE CONFIG
# =====================================
st.set_page_config(
    page_title="Skin Cancer Detection System",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================
# GLOBAL CSS
# =====================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

html, body, [data-testid="stAppViewContainer"] {
    background-color: #080C17 !important;
    color: #E2E8F4 !important;
    font-family: 'Inter', sans-serif;
}
[data-testid="stSidebar"] {
    background: #0C1020 !important;
    border-right: 1px solid #1A2235 !important;
}
[data-testid="stSidebar"] * { color: #94A3B8 !important; }

/* ---- Header ---- */
.app-header {
    display: flex; align-items: center; gap: 16px;
    padding: 28px 0 16px 0;
    border-bottom: 1px solid #1A2235;
    margin-bottom: 28px;
}
.header-icon {
    width: 56px; height: 56px; border-radius: 14px; flex-shrink: 0;
    background: linear-gradient(135deg, #2563EB 0%, #0891B2 100%);
    display: flex; align-items: center; justify-content: center;
    font-size: 26px;
    box-shadow: 0 0 28px rgba(37,99,235,0.40);
}
.header-text h1 {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.75rem; font-weight: 700;
    background: linear-gradient(90deg, #E2E8F4 0%, #7DD3FC 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin: 0; line-height: 1.15;
}
.header-text p { color: #475569; font-size: 0.82rem; margin: 4px 0 0 0; }

/* ---- Section label ---- */
.section-label {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.68rem; font-weight: 700;
    letter-spacing: 0.13em; text-transform: uppercase;
    color: #334155; margin: 0 0 10px 0;
}

/* ---- Cards ---- */
.card {
    background: #0C1120;
    border: 1px solid #1A2235;
    border-radius: 14px;
    padding: 20px 22px;
    margin-bottom: 14px;
}
.card-danger {
    background: #130608;
    border: 1px solid #7F1D1D;
    border-radius: 14px;
    padding: 20px 22px;
    margin-bottom: 14px;
}
.card-safe {
    background: #030E08;
    border: 1px solid #14532D;
    border-radius: 14px;
    padding: 20px 22px;
    margin-bottom: 14px;
}

/* ---- Primary finding ---- */
.disease-name {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.5rem; font-weight: 700; color: #E2E8F4;
    line-height: 1.2; margin-bottom: 8px;
}
.badge {
    display: inline-block; padding: 3px 12px;
    border-radius: 999px; font-size: 0.7rem; font-weight: 700;
    letter-spacing: 0.1em; text-transform: uppercase;
}
.badge-mal { background:#3B0A0A; color:#F87171; border:1px solid #7F1D1D; }
.badge-ben { background:#052E16; color:#4ADE80; border:1px solid #166534; }

/* ---- Confidence bar ---- */
.conf-row { display:flex; align-items:center; gap:12px; margin-top:14px; }
.conf-label { font-size:0.78rem; color:#475569; min-width:72px; }
.conf-track { flex:1; height:5px; background:#1A2235; border-radius:999px; overflow:hidden; }
.conf-fill  { height:100%; border-radius:999px;
              background: linear-gradient(90deg,#2563EB,#06B6D4); }
.conf-val   { font-size:0.82rem; font-weight:700; color:#E2E8F4; min-width:44px; text-align:right; }

/* ---- Gauge ---- */
.gauge-wrap { text-align:center; padding: 8px 0 4px 0; }
.gauge-val  { font-family:'Space Grotesk',sans-serif; font-size:2rem;
              font-weight:700; color:#7DD3FC; line-height:1; }
.gauge-sub  { font-size:0.72rem; color:#475569; margin-top:4px; }

/* ---- Pred rows ---- */
.pred-row {
    display:flex; align-items:center; padding:9px 0;
    border-bottom:1px solid #131D2E; gap:10px;
}
.pred-row:last-child { border-bottom:none; }
.pred-rank { font-size:0.7rem; font-weight:700; color:#2563EB;
             min-width:20px; font-family:'Space Grotesk',sans-serif; }
.pred-name { flex:1; font-size:0.85rem; color:#CBD5E1; }
.pred-bar-bg { width:60px; height:4px; background:#1A2235;
               border-radius:999px; overflow:hidden; }
.pred-bar-fill { height:100%; border-radius:999px;
                 background: linear-gradient(90deg,#2563EB,#06B6D4); }
.pred-pct  { font-size:0.8rem; font-weight:600; color:#64748B;
             min-width:40px; text-align:right; }

/* ---- ABCDE guide ---- */
.abcde-row {
    display:flex; align-items:flex-start; gap:14px;
    padding:10px 0; border-bottom:1px solid #131D2E;
}
.abcde-row:last-child { border-bottom:none; }
.abcde-letter {
    width:30px; height:30px; border-radius:8px; flex-shrink:0;
    background: linear-gradient(135deg,#1E3A5F,#0E4D6B);
    display:flex; align-items:center; justify-content:center;
    font-family:'Space Grotesk',sans-serif; font-size:0.85rem;
    font-weight:700; color:#7DD3FC;
}
.abcde-word { font-size:0.82rem; font-weight:600; color:#94A3B8; margin-bottom:2px; }
.abcde-desc { font-size:0.78rem; color:#475569; line-height:1.5; }

/* ---- Risk meter ---- */
.risk-bar-bg { height:8px; background:#1A2235; border-radius:999px;
               overflow:hidden; margin: 8px 0 4px 0; }
.risk-bar-fill-low  { height:100%; border-radius:999px; background:#4ADE80; }
.risk-bar-fill-med  { height:100%; border-radius:999px; background:#FBBF24; }
.risk-bar-fill-high { height:100%; border-radius:999px;
                      background: linear-gradient(90deg,#F87171,#DC2626); }
.risk-label { font-size:0.72rem; color:#475569; }

/* ---- Rec list ---- */
.rec-list { list-style:none; padding:0; margin:0; }
.rec-list li {
    padding:8px 0; border-bottom:1px solid #131D2E;
    font-size:0.85rem; color:#94A3B8;
    display:flex; gap:10px; align-items:flex-start;
}
.rec-list li:last-child { border-bottom:none; }
.dot { width:6px; height:6px; border-radius:50%;
       margin-top:6px; flex-shrink:0; }
.dot-r { background:#F87171; }
.dot-g { background:#4ADE80; }

/* ---- History log ---- */
.hist-row {
    display:flex; align-items:center; gap:10px;
    padding:8px 0; border-bottom:1px solid #131D2E;
    font-size:0.82rem;
}
.hist-row:last-child { border-bottom:none; }
.hist-time { color:#334155; min-width:56px; font-size:0.72rem; }
.hist-name { flex:1; color:#94A3B8; }
.hist-badge {
    font-size:0.65rem; font-weight:700; padding:2px 8px;
    border-radius:999px; letter-spacing:0.07em;
}
.hb-m { background:#3B0A0A; color:#F87171; }
.hb-b { background:#052E16; color:#4ADE80; }
.hist-pct { color:#475569; font-size:0.78rem; min-width:40px; text-align:right; }

/* ---- Meta ---- */
.meta-row { display:flex; gap:20px; margin-top:10px; }
.meta-item { display:flex; flex-direction:column; gap:1px; }
.meta-key  { font-size:0.68rem; color:#334155; text-transform:uppercase;
             letter-spacing:0.07em; }
.meta-val  { font-size:0.88rem; color:#CBD5E1; font-weight:500; }

/* ---- Divider ---- */
.div { border:none; border-top:1px solid #1A2235; margin:16px 0; }

/* ---- Sidebar disclaimer ---- */
.sd {
    background:#130E04; border:1px solid #3B2A00;
    border-radius:10px; padding:12px;
    font-size:0.76rem; color:#A38B4C; line-height:1.6;
    margin-top:14px;
}

/* ---- Streamlit overrides ---- */
.stButton > button {
    width:100%;
    background: linear-gradient(135deg,#1D4ED8 0%,#0891B2 100%) !important;
    color:#fff !important; border:none !important;
    border-radius:10px !important; padding:11px 0 !important;
    font-family:'Space Grotesk',sans-serif !important;
    font-size:0.9rem !important; font-weight:600 !important;
    box-shadow:0 4px 18px rgba(37,99,235,0.30) !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity:0.85 !important; }
.stDownloadButton > button {
    background:#0C1120 !important; color:#64748B !important;
    border:1px solid #1A2235 !important; border-radius:10px !important;
    width:100% !important; font-size:0.83rem !important;
}
.stDownloadButton > button:hover {
    border-color:#2563EB !important; color:#E2E8F4 !important;
}
[data-testid="stFileUploader"] {
    background:#0C1422 !important;
    border:1.5px dashed #1A2D44 !important;
    border-radius:14px !important; padding:14px !important;
}
.stAlert { display:none; }
h1,h2,h3 { color:#E2E8F4 !important; }
label { color:#64748B !important; font-size:0.82rem !important; }
.stTextInput input, .stSelectbox select, .stNumberInput input {
    background:#0C1120 !important; border:1px solid #1A2235 !important;
    border-radius:8px !important; color:#E2E8F4 !important;
    font-size:0.85rem !important;
}
</style>
""", unsafe_allow_html=True)

# =====================================
# CONSTANTS
# =====================================
CLASS_NAMES = ['akiec','bcc','bkl','df','mel','nv','vasc']

CLASS_INFO = {
    "akiec": "Actinic Keratosis",
    "bcc":   "Basal Cell Carcinoma",
    "bkl":   "Benign Keratosis",
    "df":    "Dermatofibroma",
    "mel":   "Melanoma",
    "nv":    "Melanocytic Nevi",
    "vasc":  "Vascular Lesion"
}

CANCER_TYPE = {
    "mel":"MALIGNANT","bcc":"MALIGNANT","akiec":"MALIGNANT",
    "bkl":"BENIGN","df":"BENIGN","nv":"BENIGN","vasc":"BENIGN"
}

DISEASE_DETAILS = {
    "akiec": "A rough, scaly patch caused by prolonged UV exposure. Considered precancerous — untreated cases can progress to squamous cell carcinoma.",
    "bcc":   "Most common skin cancer, arising from basal cells. Grows slowly and rarely metastasises, but causes local destruction if left untreated.",
    "bkl":   "Non-cancerous waxy or wart-like growth. Generally harmless; treatment is only needed for cosmetic reasons or irritation.",
    "df":    "Benign fibrous skin nodule, often from minor trauma. Firm, dimples inward when pinched. Rarely requires treatment.",
    "mel":   "Most dangerous skin cancer. Arises in melanocytes and can metastasise rapidly. Early detection dramatically improves survival rates.",
    "nv":    "Common benign moles. Usually harmless; however, any change in ABCDE features warrants urgent dermatological review.",
    "vasc":  "Lesions from abnormal blood vessels (hemangiomas, angiokeratomas). Typically benign but may require treatment for bleeding or cosmetics."
}

ICD10 = {
    "akiec":"L57.0","bcc":"C44","bkl":"L82.1",
    "df":"D23","mel":"C43","nv":"D22","vasc":"D18.0"
}

URGENCY = {
    "mel":"URGENT — same week","bcc":"HIGH — within 2 weeks",
    "akiec":"MODERATE — within 1 month","bkl":"LOW — routine",
    "df":"LOW — routine","nv":"LOW — routine","vasc":"LOW — routine"
}

MALIGNANT_RECS = [
    "Consult a board-certified dermatologist immediately.",
    "A biopsy and histopathological evaluation is strongly advised.",
    "Avoid prolonged UV/sun exposure; use SPF 50+ sunscreen.",
    "Monitor the lesion for changes in shape, colour, or size.",
    "Do not attempt home removal — seek professional care.",
    "This result is AI-assisted and is NOT a clinical diagnosis.",
]
BENIGN_RECS = [
    "Continue routine monthly self-examination.",
    "Apply broad-spectrum SPF 30+ sunscreen daily.",
    "Schedule a yearly full-body dermatology check-up.",
    "Seek evaluation immediately if the lesion changes.",
    "This result is AI-assisted and is NOT a clinical diagnosis.",
]

ABCDE = [
    ("A","Asymmetry",     "One half of the mole does not match the other half in shape or colour."),
    ("B","Border",        "Edges are irregular, ragged, notched, or blurred instead of smooth."),
    ("C","Colour",        "Variation in colour — shades of brown, black, red, white, or blue."),
    ("D","Diameter",      "Larger than 6 mm (about the size of a pencil eraser) is concerning."),
    ("E","Evolution",     "Any change in size, shape, colour, or new symptoms like bleeding."),
]

# =====================================
# SESSION STATE — analysis history
# =====================================
if "history" not in st.session_state:
    st.session_state.history = []

# =====================================
# SIDEBAR
# =====================================
with st.sidebar:
    st.markdown("""
    <div style="padding:18px 0 6px 0; display:flex; align-items:center; gap:10px;">
        <div style="width:38px;height:38px;border-radius:10px;
                    background:linear-gradient(135deg,#2563EB,#06B6D4);
                    display:flex;align-items:center;justify-content:center;font-size:18px;">🔬</div>
        <div>
            <div style="font-family:'Space Grotesk',sans-serif;font-size:0.95rem;
                        font-weight:700;color:#E2E8F4;">Skin Cancer Detection</div>
            <div style="font-size:0.68rem;color:#334155;letter-spacing:0.05em;">
                AI Diagnostic System v2.0</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<p class="section-label" style="margin-top:18px;">Detectable Conditions</p>',
                unsafe_allow_html=True)
    conditions = [
        ("MEL","Melanoma","MALIGNANT"),
        ("BCC","Basal Cell Carcinoma","MALIGNANT"),
        ("AKIEC","Actinic Keratosis","MALIGNANT"),
        ("BKL","Benign Keratosis","BENIGN"),
        ("NV","Melanocytic Nevi","BENIGN"),
        ("DF","Dermatofibroma","BENIGN"),
        ("VASC","Vascular Lesion","BENIGN"),
    ]
    for code, name, ctype in conditions:
        col = "#F87171" if ctype=="MALIGNANT" else "#4ADE80"
        bg  = "#3B0A0A" if ctype=="MALIGNANT" else "#052E16"
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:8px;padding:5px 0;'
            f'border-bottom:1px solid #131D2E;">'
            f'<span style="background:{bg};color:{col};border-radius:4px;'
            f'padding:1px 6px;font-size:0.65rem;font-weight:700;'
            f'font-family:Space Grotesk,sans-serif;">{code}</span>'
            f'<span style="font-size:0.82rem;color:#64748B;">{name}</span></div>',
            unsafe_allow_html=True
        )

    st.markdown('<p class="section-label" style="margin-top:18px;">Model Info</p>',
                unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size:0.8rem;color:#475569;line-height:1.8;">
        Dataset · <strong style="color:#64748B;">HAM10000</strong><br>
        Framework · TensorFlow / Keras<br>
        Classes · 7 skin lesion types<br>
        Input · Dermoscopy images
    </div>""", unsafe_allow_html=True)

    # History in sidebar
    if st.session_state.history:
        st.markdown('<p class="section-label" style="margin-top:18px;">Session History</p>',
                    unsafe_allow_html=True)
        for h in reversed(st.session_state.history[-5:]):
            bc = "#3B0A0A" if h["type"]=="MALIGNANT" else "#052E16"
            fc = "#F87171" if h["type"]=="MALIGNANT" else "#4ADE80"
            st.markdown(
                f'<div class="hist-row">'
                f'<span class="hist-time">{h["time"]}</span>'
                f'<span class="hist-name">{h["disease"]}</span>'
                f'<span class="hist-badge" style="background:{bc};color:{fc};">'
                f'{"MAL" if h["type"]=="MALIGNANT" else "BEN"}</span>'
                f'<span class="hist-pct">{h["conf"]:.0f}%</span>'
                f'</div>', unsafe_allow_html=True
            )

    st.markdown("""
    <div class="sd">⚠️ <strong style="color:#C09A5C;">Educational use only.</strong><br>
    This system does not provide medical advice. Always consult a qualified
    dermatologist for diagnosis and treatment.</div>
    """, unsafe_allow_html=True)

# =====================================
# LOAD MODEL
# =====================================
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(os.path.join("models", "skin_cancer_model.keras"))

model = load_model()

# =====================================
# PREPROCESSING
# =====================================
def preprocess_image(image):
    img = image.convert("RGB")
    s = model.input_shape
    if len(s) == 4:
        img = img.resize((s[2], s[1]))
        arr = np.array(img) / 255.0
        return np.expand_dims(arr, axis=0)
    else:
        img = img.resize((64, 64))
        arr = (np.array(img) / 255.0).flatten()
        exp = s[1]
        arr = arr[:exp] if arr.shape[0] > exp else np.pad(arr, (0, exp - arr.shape[0]))
        return np.expand_dims(arr, axis=0)

# =====================================
# PDF REPORT
# =====================================
def generate_pdf_report(patient, disease, label, confidence, cancer_type, description):
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, leftMargin=0.75*inch, rightMargin=0.75*inch,
                            topMargin=0.75*inch, bottomMargin=0.75*inch)
    styles = getSampleStyleSheet()
    bold   = ParagraphStyle("Bold", parent=styles["Normal"], fontName="Helvetica-Bold")
    title_s= ParagraphStyle("T", parent=styles["Title"],  fontSize=16, spaceAfter=4)
    h2_s   = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=12, spaceAfter=4)
    body_s = ParagraphStyle("B", parent=styles["BodyText"], fontSize=10, leading=15)
    small_s= ParagraphStyle("S", parent=styles["Italic"],  fontSize=8,  textColor=rl_colors.grey)

    content = []
    content.append(Paragraph("SKIN CANCER DETECTION SYSTEM", title_s))
    content.append(Paragraph("AI-Assisted Diagnostic Report", styles["Normal"]))
    content.append(Spacer(1, 8))
    content.append(HRFlowable(width="100%", thickness=1, color=rl_colors.HexColor("#CCCCCC")))
    content.append(Spacer(1, 10))

    # Patient info table
    rtime = datetime.now().strftime("%d %B %Y, %H:%M")
    rid   = f"SCDS-{datetime.now().strftime('%Y%m%d%H%M%S')}"
    pat_data = [
        ["Patient Name", patient.get("name","—"),   "Report Date", rtime],
        ["Age",          str(patient.get("age","—")),"Report ID",   rid],
        ["Gender",       patient.get("gender","—"),  "ICD-10 Code", ICD10.get(label,"—")],
        ["Skin Type",    patient.get("skin","—"),     "Urgency",     URGENCY.get(label,"—")],
    ]
    tbl = Table(pat_data, colWidths=[1.2*inch,2*inch,1.2*inch,2.5*inch])
    tbl.setStyle(TableStyle([
        ("FONTNAME",  (0,0),(-1,-1), "Helvetica"),
        ("FONTNAME",  (0,0),(0,-1),  "Helvetica-Bold"),
        ("FONTNAME",  (2,0),(2,-1),  "Helvetica-Bold"),
        ("FONTSIZE",  (0,0),(-1,-1), 9),
        ("ROWBACKGROUNDS",(0,0),(-1,-1),[rl_colors.HexColor("#F7F7F7"), rl_colors.white]),
        ("GRID",      (0,0),(-1,-1), 0.4, rl_colors.HexColor("#DDDDDD")),
        ("PADDING",   (0,0),(-1,-1), 5),
    ]))
    content.append(tbl)
    content.append(Spacer(1, 14))

    content.append(Paragraph("Diagnostic Result", h2_s))
    content.append(HRFlowable(width="100%", thickness=0.5, color=rl_colors.HexColor("#DDDDDD")))
    content.append(Spacer(1, 6))
    res_data = [
        ["Predicted Condition", disease],
        ["Cancer Classification", cancer_type],
        ["AI Confidence Score", f"{confidence:.2f}%"],
    ]
    res_tbl = Table(res_data, colWidths=[2.2*inch, 4.7*inch])
    res_tbl.setStyle(TableStyle([
        ("FONTNAME",(0,0),(0,-1),"Helvetica-Bold"),
        ("FONTNAME",(1,0),(1,-1),"Helvetica"),
        ("FONTSIZE",(0,0),(-1,-1),10),
        ("GRID",(0,0),(-1,-1),0.4,rl_colors.HexColor("#DDDDDD")),
        ("ROWBACKGROUNDS",(0,0),(-1,-1),[rl_colors.HexColor("#F7F7F7"),rl_colors.white]),
        ("PADDING",(0,0),(-1,-1),6),
        ("TEXTCOLOR",(1,1),(1,1),
         rl_colors.HexColor("#CC0000") if cancer_type=="MALIGNANT" else rl_colors.HexColor("#006600")),
        ("FONTNAME",(1,1),(1,1),"Helvetica-Bold"),
    ]))
    content.append(res_tbl)
    content.append(Spacer(1, 14))

    content.append(Paragraph("Disease Description", h2_s))
    content.append(HRFlowable(width="100%", thickness=0.5, color=rl_colors.HexColor("#DDDDDD")))
    content.append(Spacer(1, 6))
    content.append(Paragraph(description, body_s))
    content.append(Spacer(1, 14))

    content.append(Paragraph("Medical Recommendations", h2_s))
    content.append(HRFlowable(width="100%", thickness=0.5, color=rl_colors.HexColor("#DDDDDD")))
    content.append(Spacer(1, 6))
    recs = MALIGNANT_RECS if cancer_type=="MALIGNANT" else BENIGN_RECS
    for r in recs:
        content.append(Paragraph(f"• {r}", body_s))
    content.append(Spacer(1, 14))

    content.append(Paragraph("ABCDE Warning Signs", h2_s))
    content.append(HRFlowable(width="100%", thickness=0.5, color=rl_colors.HexColor("#DDDDDD")))
    content.append(Spacer(1, 6))
    for letter, word, desc in ABCDE:
        content.append(Paragraph(f"<b>{letter} – {word}:</b> {desc}", body_s))
    content.append(Spacer(1, 14))

    content.append(HRFlowable(width="100%", thickness=0.5, color=rl_colors.HexColor("#DDDDDD")))
    content.append(Spacer(1, 6))
    content.append(Paragraph(
        "Disclaimer: This report is generated by an AI system trained on the HAM10000 dataset. "
        "It is intended for educational and screening purposes only. It must NOT be used as a "
        "substitute for professional medical diagnosis or treatment.",
        small_s
    ))
    doc.build(content)
    pdf = buffer.getvalue()
    buffer.close()
    return pdf

# =====================================
# MAIN UI — HEADER
# =====================================
st.markdown("""
<div class="app-header">
    <div class="header-icon">🔬</div>
    <div class="header-text">
        <h1>Skin Cancer Detection System</h1>
        <p>AI-powered dermoscopy analysis · HAM10000 · 7 lesion categories</p>
    </div>
</div>
""", unsafe_allow_html=True)

# =====================================
# PATIENT INFO FORM
# =====================================
with st.expander("📋  Patient Information  (optional — included in report)", expanded=False):
    pi1, pi2, pi3, pi4 = st.columns(4)
    with pi1:
        p_name   = st.text_input("Patient Name", placeholder="Full name")
    with pi2:
        p_age    = st.number_input("Age", min_value=1, max_value=120, value=30, step=1)
    with pi3:
        p_gender = st.selectbox("Gender", ["—","Male","Female","Other"])
    with pi4:
        p_skin   = st.selectbox("Fitzpatrick Skin Type",
                                ["—","Type I (Very fair)","Type II (Fair)",
                                 "Type III (Medium)","Type IV (Olive)",
                                 "Type V (Brown)","Type VI (Dark)"])
    p_notes = st.text_area("Clinical Notes", placeholder="Any symptoms, duration, previous history…",
                           height=68)

patient = {
    "name":   p_name   if p_name   else "—",
    "age":    p_age,
    "gender": p_gender if p_gender != "—" else "—",
    "skin":   p_skin   if p_skin   != "—" else "—",
    "notes":  p_notes  if p_notes  else "—",
}

st.markdown("<hr class='div'>", unsafe_allow_html=True)

# =====================================
# MAIN TWO-COLUMN LAYOUT
# =====================================
col_left, col_right = st.columns([1, 1.4], gap="large")

# ---- LEFT ----
with col_left:
    st.markdown('<p class="section-label">Image Upload</p>', unsafe_allow_html=True)
    uploaded_image = st.file_uploader(
        "Upload dermoscopy or clinical image",
        type=["jpg","jpeg","png"],
        label_visibility="collapsed"
    )

    if uploaded_image:
        image = Image.open(uploaded_image)
        st.image(image, use_container_width=True, caption="")
        fmt = image.format if image.format else uploaded_image.type.split("/")[-1].upper()
        w, h = image.size
        st.markdown(
            f'<div class="meta-row">'
            f'<div class="meta-item"><span class="meta-key">Format</span>'
            f'<span class="meta-val">{fmt}</span></div>'
            f'<div class="meta-item"><span class="meta-key">Dimensions</span>'
            f'<span class="meta-val">{w} × {h} px</span></div>'
            f'<div class="meta-item"><span class="meta-key">File size</span>'
            f'<span class="meta-val">{len(uploaded_image.getvalue())//1024} KB</span></div>'
            f'</div><hr class="div">',
            unsafe_allow_html=True
        )
        run_analysis = st.button("🔍  Analyse Lesion", use_container_width=True)
    else:
        st.markdown("""
        <div style="border:1.5px dashed #1A2D44;border-radius:14px;background:#0C1422;
                    padding:52px 20px;text-align:center;">
            <div style="font-size:2.2rem;margin-bottom:12px;">🩺</div>
            <div style="font-size:0.85rem;color:#334155;">
                Drop a skin lesion image here<br>
                <span style="font-size:0.78rem;color:#1E2D44;">JPG · JPEG · PNG</span>
            </div>
        </div>""", unsafe_allow_html=True)
        run_analysis = False

    # ---- ABCDE Guide ----
    st.markdown("<hr class='div'>", unsafe_allow_html=True)
    st.markdown('<p class="section-label">ABCDE Dermoscopy Guide</p>', unsafe_allow_html=True)
    st.markdown('<div class="card">', unsafe_allow_html=True)
    for letter, word, desc in ABCDE:
        st.markdown(
            f'<div class="abcde-row">'
            f'<div class="abcde-letter">{letter}</div>'
            f'<div><div class="abcde-word">{word}</div>'
            f'<div class="abcde-desc">{desc}</div></div></div>',
            unsafe_allow_html=True
        )
    st.markdown('</div>', unsafe_allow_html=True)

# ---- RIGHT ----
with col_right:
    if uploaded_image and run_analysis:
        with st.spinner("Analysing lesion…"):
            img_array = preprocess_image(image)
            preds     = model.predict(img_array, verbose=0)[0]

        top_idx      = np.argsort(preds)[::-1]
        best_idx     = top_idx[0]
        label        = CLASS_NAMES[best_idx]
        confidence   = float(preds[best_idx]) * 100
        disease      = CLASS_INFO[label]
        cancer_type  = CANCER_TYPE[label]
        is_mal       = cancer_type == "MALIGNANT"
        badge_cls    = "badge-mal" if is_mal else "badge-ben"
        badge_icon   = "⚠" if is_mal else "✓"
        dot_cls      = "dot-r" if is_mal else "dot-g"
        card_cls     = "card-danger" if is_mal else "card-safe"
        recs         = MALIGNANT_RECS if is_mal else BENIGN_RECS

        # Save to history
        st.session_state.history.append({
            "time":    datetime.now().strftime("%H:%M"),
            "disease": disease,
            "type":    cancer_type,
            "conf":    confidence,
            "label":   label,
        })

        # ---- Primary Finding ----
        st.markdown(
            f'<div class="{card_cls}">'
            f'<div class="section-label">Primary Finding</div>'
            f'<div class="disease-name">{disease}</div>'
            f'<span class="badge {badge_cls}">{badge_icon} {cancer_type}</span>'
            f'&nbsp;&nbsp;<span style="font-size:0.75rem;color:#334155;">'
            f'ICD-10: {ICD10.get(label,"—")}</span>'
            f'<div class="conf-row">'
            f'<span class="conf-label">Confidence</span>'
            f'<div class="conf-track"><div class="conf-fill" '
            f'style="width:{min(confidence,100):.1f}%;"></div></div>'
            f'<span class="conf-val">{confidence:.1f}%</span>'
            f'</div>'
            f'<div style="margin-top:12px;font-size:0.78rem;color:#475569;">'
            f'Referral urgency: <strong style="color:#94A3B8;">{URGENCY.get(label,"—")}</strong>'
            f'</div></div>',
            unsafe_allow_html=True
        )

        # ---- Risk Level ----
        risk_pct = confidence if is_mal else (100 - confidence)
        risk_lbl = "HIGH" if risk_pct>70 else ("MODERATE" if risk_pct>40 else "LOW")
        risk_cls = "risk-bar-fill-high" if risk_pct>70 else \
                   ("risk-bar-fill-med" if risk_pct>40 else "risk-bar-fill-low")
        risk_col = "#F87171" if risk_pct>70 else ("#FBBF24" if risk_pct>40 else "#4ADE80")
        st.markdown(
            f'<div class="card">'
            f'<div class="section-label">Risk Assessment</div>'
            f'<div style="display:flex;justify-content:space-between;align-items:center;">'
            f'<span style="font-size:0.85rem;color:#94A3B8;">Overall Risk Level</span>'
            f'<span style="font-size:0.85rem;font-weight:700;color:{risk_col};">{risk_lbl}</span>'
            f'</div>'
            f'<div class="risk-bar-bg"><div class="{risk_cls}" '
            f'style="width:{min(risk_pct,100):.0f}%;"></div></div>'
            f'<div class="risk-label">Based on model confidence · {risk_pct:.0f}% risk signal</div>'
            f'</div>',
            unsafe_allow_html=True
        )

        r1, r2 = st.columns(2, gap="small")

        # ---- Description ----
        with r1:
            st.markdown(
                f'<div class="card" style="height:100%;">'
                f'<div class="section-label">About This Condition</div>'
                f'<div style="font-size:0.85rem;color:#64748B;line-height:1.7;">'
                f'{DISEASE_DETAILS[label]}</div>'
                f'</div>',
                unsafe_allow_html=True
            )

        # ---- Top 3 Predictions ----
        with r2:
            rows_html = ""
            for rank, i in enumerate(top_idx[:3]):
                n    = CLASS_INFO[CLASS_NAMES[i]]
                pct  = preds[i] * 100
                bw   = int(min(pct, 100))
                rows_html += (
                    '<div class="pred-row">'
                    f'<span class="pred-rank">&#35;{rank+1}</span>'
                    f'<span class="pred-name">{n}</span>'
                    f'<div class="pred-bar-bg"><div class="pred-bar-fill" style="width:{bw}%;"></div></div>'
                    f'<span class="pred-pct">{pct:.1f}%</span>'
                    '</div>'
                )
            st.markdown(
                '<div class="card" style="height:100%;">'
                '<div class="section-label">Top Predictions</div>'
                + rows_html + '</div>',
                unsafe_allow_html=True
            )

        # ---- All 7 class probabilities ----
        st.markdown('<div class="card"><div class="section-label">Full Class Probabilities</div>',
                    unsafe_allow_html=True)
        sorted_all = np.argsort(preds)[::-1]
        for i in sorted_all:
            n   = CLASS_INFO[CLASS_NAMES[i]]
            pct = preds[i] * 100
            bw  = int(min(pct,100))
            ct  = CANCER_TYPE[CLASS_NAMES[i]]
            bc  = "#2563EB" if ct=="MALIGNANT" else "#059669"
            st.markdown(
                f'<div style="display:flex;align-items:center;gap:10px;padding:5px 0;'
                f'border-bottom:1px solid #131D2E;">'
                f'<span style="font-size:0.78rem;color:#64748B;min-width:140px;">{n}</span>'
                f'<div style="flex:1;height:4px;background:#1A2235;border-radius:999px;overflow:hidden;">'
                f'<div style="width:{bw}%;height:100%;border-radius:999px;background:{bc};"></div></div>'
                f'<span style="font-size:0.78rem;color:#475569;min-width:40px;text-align:right;">'
                f'{pct:.1f}%</span></div>',
                unsafe_allow_html=True
            )
        st.markdown('</div>', unsafe_allow_html=True)

        # ---- Recommendations ----
        rec_items = "".join([
            f'<li><div class="dot {dot_cls}"></div><span>{r}</span></li>'
            for r in recs
        ])
        st.markdown(
            f'<div class="{card_cls}">'
            f'<div class="section-label">Clinical Recommendations</div>'
            f'<ul class="rec-list">{rec_items}</ul>'
            f'</div>',
            unsafe_allow_html=True
        )

        # ---- Patient notes echo ----
        if patient["notes"] != "—":
            st.markdown(
                f'<div class="card">'
                f'<div class="section-label">Clinical Notes</div>'
                f'<div style="font-size:0.83rem;color:#64748B;line-height:1.6;">'
                f'{patient["notes"]}</div></div>',
                unsafe_allow_html=True
            )

        # ---- Downloads ----
        txt_report = (
            f"SKIN CANCER DETECTION SYSTEM\n"
            f"AI-Assisted Diagnostic Report\n"
            f"{'='*44}\n"
            f"Patient Name      : {patient['name']}\n"
            f"Age               : {patient['age']}\n"
            f"Gender            : {patient['gender']}\n"
            f"Skin Type         : {patient['skin']}\n"
            f"Report Date       : {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}\n"
            f"Report ID         : SCDS-{datetime.now().strftime('%Y%m%d%H%M%S')}\n"
            f"{'='*44}\n"
            f"Predicted Disease : {disease}\n"
            f"Cancer Type       : {cancer_type}\n"
            f"ICD-10 Code       : {ICD10.get(label,'—')}\n"
            f"Confidence        : {confidence:.2f}%\n"
            f"Urgency           : {URGENCY.get(label,'—')}\n"
            f"\nDescription:\n{DISEASE_DETAILS[label]}\n"
            f"\nRecommendations:\n" +
            "\n".join([f"  • {r}" for r in recs]) +
            f"\n\nClinical Notes:\n{patient['notes']}\n"
            f"{'='*44}\n"
            f"DISCLAIMER: This is AI-generated and NOT a medical diagnosis.\n"
        )

        d1, d2 = st.columns(2, gap="small")
        with d1:
            st.download_button(
                label="📄 Download TXT Report",
                data=txt_report,
                file_name=f"SCDS_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain",
                use_container_width=True
            )
        with d2:
            pdf_data = generate_pdf_report(
                patient, disease, label, confidence, cancer_type, DISEASE_DETAILS[label]
            )
            st.download_button(
                label="📥 Download PDF Report",
                data=pdf_data,
                file_name=f"SCDS_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                mime="application/pdf",
                use_container_width=True
            )

    elif not uploaded_image:
        st.markdown("""
        <div class="card" style="padding:52px 24px;text-align:center;margin-top:0;">
            <div style="font-size:2.4rem;margin-bottom:14px;">🩻</div>
            <div style="font-family:'Space Grotesk',sans-serif;font-size:1rem;
                        font-weight:600;color:#334155;margin-bottom:8px;">
                No image loaded</div>
            <div style="font-size:0.82rem;color:#1E2D44;line-height:1.8;">
                Upload a dermoscopy or clinical skin lesion image<br>
                to begin AI-assisted analysis across 7 categories.
            </div>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="card" style="padding:52px 24px;text-align:center;">
            <div style="font-size:2rem;margin-bottom:12px;">🔍</div>
            <div style="font-size:0.88rem;color:#475569;">
                Press <strong style="color:#7DD3FC;">Analyse Lesion</strong>
                to run the AI classification model.
            </div>
        </div>""", unsafe_allow_html=True)