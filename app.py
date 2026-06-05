import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model
from fpdf import FPDF
import pickle
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import base64
import os
from train import PositionalEncoding, clean_text, build_model
from collections import Counter

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="IntelliMed · Healthcare NLP",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  PREMIUM CSS THEME  (dark‑teal glassmorphism)
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;600&display=swap');

/* ── Reset & base ── */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background: #050d1a !important;
    color: #e2eaf7 !important;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, header, footer, [data-testid="stDecoration"] { display: none !important; }

/* ── Animated gradient background ── */
[data-testid="stAppViewContainer"] {
    background: radial-gradient(ellipse at 20% 20%, #0a2540 0%, #050d1a 60%),
                radial-gradient(ellipse at 80% 80%, #001a2e 0%, transparent 70%);
    min-height: 100vh;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #071a2e 0%, #0a1f35 100%) !important;
    border-right: 1px solid rgba(0, 210, 190, 0.15) !important;
    box-shadow: 4px 0 30px rgba(0, 0, 0, 0.4) !important;
}
[data-testid="stSidebar"] * { color: #c8d8f0 !important; }

/* ── Sidebar logo block ── */
.sidebar-logo {
    text-align: center;
    padding: 2rem 1rem 1.5rem;
}
.sidebar-logo .logo-icon {
    font-size: 3.5rem;
    display: block;
    margin-bottom: 0.5rem;
    filter: drop-shadow(0 0 18px rgba(0, 210, 190, 0.6));
    animation: pulse-glow 3s ease-in-out infinite;
}
@keyframes pulse-glow {
    0%, 100% { filter: drop-shadow(0 0 18px rgba(0, 210, 190, 0.6)); }
    50%       { filter: drop-shadow(0 0 32px rgba(0, 210, 190, 0.9)); }
}
.sidebar-logo h2 {
    font-size: 1.6rem !important;
    font-weight: 800 !important;
    background: linear-gradient(135deg, #00d2be, #4fc3f7) !important;
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    margin-bottom: 0.25rem !important;
}
.sidebar-logo p {
    font-size: 0.78rem;
    color: #5f8ab0 !important;
    letter-spacing: 2px;
    text-transform: uppercase;
}

/* ── Nav radio buttons ── */
[data-testid="stRadio"] label {
    display: flex !important;
    align-items: center !important;
    gap: 0.5rem !important;
    padding: 0.65rem 1rem !important;
    border-radius: 10px !important;
    font-size: 0.92rem !important;
    font-weight: 500 !important;
    color: #8aafd4 !important;
    transition: all 0.25s !important;
    cursor: pointer !important;
}
[data-testid="stRadio"] label:hover {
    background: rgba(0, 210, 190, 0.08) !important;
    color: #00d2be !important;
}
[data-testid="stRadio"] [data-checked="true"] label,
[data-testid="stRadio"] label[data-selected="true"] {
    background: linear-gradient(135deg, rgba(0,210,190,0.15), rgba(79,195,247,0.1)) !important;
    color: #00d2be !important;
    border: 1px solid rgba(0,210,190,0.3) !important;
}
[data-testid="stRadio"] [role="radio"] { display: none !important; }

/* ── Divider ── */
hr { border-color: rgba(0, 210, 190, 0.12) !important; margin: 1rem 0 !important; }

/* ── Page header ── */
.page-header {
    margin-bottom: 2rem;
}
.page-header h1 {
    font-size: 2.4rem;
    font-weight: 900;
    background: linear-gradient(135deg, #00d2be 0%, #4fc3f7 50%, #a78bfa 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1.15;
    margin-bottom: 0.4rem;
}
.page-header p {
    color: #5f8ab0;
    font-size: 0.97rem;
    font-weight: 400;
}

/* ── Glass card ── */
.glass-card {
    background: rgba(10, 28, 50, 0.7);
    border: 1px solid rgba(0, 210, 190, 0.12);
    border-radius: 18px;
    padding: 1.8rem;
    backdrop-filter: blur(14px);
    box-shadow: 0 8px 40px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255,255,255,0.05);
    transition: transform 0.25s, box-shadow 0.25s;
    margin-bottom: 1.2rem;
}
.glass-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 16px 50px rgba(0,0,0,0.45), 0 0 30px rgba(0,210,190,0.06);
}

/* ── KPI metric cards ── */
.kpi-row {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 1.2rem;
    margin-bottom: 1.8rem;
}
.kpi-card {
    background: linear-gradient(135deg, rgba(10,28,50,0.9), rgba(7,22,40,0.95));
    border: 1px solid rgba(0, 210, 190, 0.18);
    border-radius: 16px;
    padding: 1.6rem 1.4rem;
    position: relative;
    overflow: hidden;
    transition: transform 0.25s, box-shadow 0.25s;
}
.kpi-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #00d2be, #4fc3f7);
    border-radius: 16px 16px 0 0;
}
.kpi-card:hover { transform: translateY(-4px); box-shadow: 0 12px 40px rgba(0, 210, 190, 0.12); }
.kpi-icon { font-size: 1.8rem; margin-bottom: 0.5rem; }
.kpi-value {
    font-size: 2.2rem;
    font-weight: 900;
    background: linear-gradient(135deg, #00d2be, #4fc3f7);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1.1;
}
.kpi-label {
    font-size: 0.78rem;
    font-weight: 600;
    color: #4a7090;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-top: 0.35rem;
}

/* ── Section titles ── */
.section-title {
    font-size: 1.1rem;
    font-weight: 700;
    color: #00d2be;
    letter-spacing: 0.5px;
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.section-title::after {
    content: '';
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, rgba(0,210,190,0.3), transparent);
    margin-left: 0.5rem;
}

/* ── Result panel ── */
.result-panel {
    background: rgba(10, 28, 50, 0.8);
    border: 1px solid rgba(0, 210, 190, 0.15);
    border-radius: 18px;
    padding: 2rem;
    backdrop-filter: blur(12px);
    height: 100%;
}

/* ── Prediction specialty ── */
.specialty-badge {
    display: inline-block;
    background: linear-gradient(135deg, rgba(0,210,190,0.15), rgba(79,195,247,0.1));
    border: 1px solid rgba(0,210,190,0.35);
    border-radius: 12px;
    padding: 0.8rem 1.4rem;
    font-size: 1.6rem;
    font-weight: 800;
    color: #00d2be;
    margin-bottom: 1.4rem;
    letter-spacing: 0.5px;
}

/* ── Confidence bar ── */
.conf-bar-track {
    height: 10px;
    background: rgba(255,255,255,0.06);
    border-radius: 999px;
    overflow: hidden;
    margin: 0.6rem 0 0.35rem;
}
.conf-bar-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #00d2be, #4fc3f7);
    transition: width 0.8s cubic-bezier(0.4, 0, 0.2, 1);
    box-shadow: 0 0 12px rgba(0,210,190,0.5);
}

/* ── Word badge chips ── */
.chip {
    display: inline-block;
    background: rgba(0,210,190,0.1);
    border: 1px solid rgba(0,210,190,0.25);
    color: #7ee8de;
    border-radius: 999px;
    padding: 4px 14px;
    font-size: 0.82rem;
    font-weight: 600;
    margin: 4px 4px 0 0;
    font-family: 'JetBrains Mono', monospace;
}

/* ── Download btn ── */
.dl-btn {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 0.6rem;
    width: 100%;
    padding: 0.9rem 1.5rem;
    background: linear-gradient(135deg, #00d2be, #0ea5e9);
    color: #050d1a;
    border: none;
    border-radius: 12px;
    font-size: 0.95rem;
    font-weight: 700;
    cursor: pointer;
    text-decoration: none;
    transition: all 0.25s;
    box-shadow: 0 4px 20px rgba(0,210,190,0.3);
    margin-top: 1rem;
}
.dl-btn:hover {
    box-shadow: 0 8px 30px rgba(0,210,190,0.45);
    transform: translateY(-2px);
    color: #050d1a;
}

/* ── Stacked Analysis chip ── */
.analysis-tag {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    background: rgba(167,139,250,0.1);
    border: 1px solid rgba(167,139,250,0.25);
    color: #c4b5fd;
    border-radius: 999px;
    padding: 4px 14px;
    font-size: 0.82rem;
    font-weight: 600;
    margin: 4px 4px 0 0;
}

/* ── Matplotlib dark patches ── */
.stPlotlyChart, [data-testid="stImage"] { border-radius: 12px; overflow: hidden; }

/* ── Text area ── */
.stTextArea textarea {
    background: rgba(7, 20, 38, 0.85) !important;
    border: 1px solid rgba(0,210,190,0.2) !important;
    border-radius: 12px !important;
    color: #c8d8f0 !important;
    font-size: 0.95rem !important;
    line-height: 1.7 !important;
    padding: 1rem !important;
    resize: vertical !important;
    transition: border-color 0.2s !important;
}
.stTextArea textarea:focus {
    border-color: #00d2be !important;
    box-shadow: 0 0 0 2px rgba(0,210,190,0.18) !important;
}

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    background: rgba(7, 20, 38, 0.7) !important;
    border: 2px dashed rgba(0,210,190,0.2) !important;
    border-radius: 12px !important;
    color: #5f8ab0 !important;
}

/* ── Analyze button ── */
.stButton > button {
    width: 100% !important;
    background: linear-gradient(135deg, #00d2be 0%, #0ea5e9 100%) !important;
    color: #050d1a !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.85rem 2rem !important;
    cursor: pointer !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 20px rgba(0,210,190,0.3) !important;
    letter-spacing: 0.3px !important;
}
.stButton > button:hover {
    box-shadow: 0 8px 32px rgba(0,210,190,0.5) !important;
    transform: translateY(-2px) !important;
}

/* ── Spinner override ── */
[data-testid="stSpinner"] > div { border-color: #00d2be transparent transparent transparent !important; }

/* ── Dataframe ── */
[data-testid="stDataFrame"] {
    border: 1px solid rgba(0,210,190,0.12) !important;
    border-radius: 12px !important;
    overflow: hidden !important;
}

/* ── Radio horizontal ── */
[data-testid="stRadio"][data-horizontal="true"] label {
    padding: 0.45rem 1rem !important;
}

/* ── Caption text ── */
.stCaption { color: #4a7090 !important; }

/* ── Sidebar version badge ── */
.version-badge {
    text-align: center;
    margin-top: 1.5rem;
    padding: 0.5rem;
    background: rgba(0,210,190,0.06);
    border: 1px solid rgba(0,210,190,0.12);
    border-radius: 8px;
    font-size: 0.72rem;
    color: #2d5a7a;
    letter-spacing: 1px;
}

/* ── Alert boxes ── */
[data-testid="stAlert"] {
    border-radius: 12px !important;
    background: rgba(7,20,38,0.8) !important;
    border: 1px solid rgba(0,210,190,0.2) !important;
}

/* ── Select box ── */
[data-testid="stSelectbox"] select,
.stSelectbox > div > div {
    background: rgba(7,20,38,0.85) !important;
    border: 1px solid rgba(0,210,190,0.2) !important;
    color: #c8d8f0 !important;
    border-radius: 10px !important;
}

/* ── Heatmap figure bg ── */
figure { background: transparent !important; }

</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  MATPLOTLIB DARK THEME  (globally applied)
# ─────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor":  "#071422",
    "axes.facecolor":    "#071422",
    "axes.edgecolor":    "#0d2e4e",
    "axes.labelcolor":   "#8aafd4",
    "xtick.color":       "#5f8ab0",
    "ytick.color":       "#5f8ab0",
    "text.color":        "#c8d8f0",
    "grid.color":        "#0d2e4e",
    "grid.linestyle":    "--",
    "grid.alpha":        0.5,
    "font.family":       "sans-serif",
})
TEAL   = "#00d2be"
BLUE   = "#4fc3f7"
PURPLE = "#a78bfa"

# ─────────────────────────────────────────────
#  AUTO-TRAIN IF ARTIFACTS ARE MISSING
# ─────────────────────────────────────────────
def _run_auto_train(status_callback=None):
    """Generate synthetic data + train a lightweight model in-process."""
    import random, re, pickle
    from tensorflow.keras.preprocessing.text import Tokenizer as KTokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences as kpad
    from sklearn.preprocessing import LabelEncoder as SKLabelEncoder
    from sklearn.model_selection import train_test_split

    if status_callback: status_callback("📦 Generating synthetic medical dataset…", 10)

    # ── Synthetic data (mirrors generate_data.py) ──
    specialties = {
        'Cardiology':   ['heart','rhythm','arrhythmia','myocardial','infarction','chest pain','echocardiogram','valve','murmur','hypertension','atrial fibrillation','coronary','artery','stent','angioplasty','tachycardia','bradycardia'],
        'Neurology':    ['brain','nerve','seizure','stroke','epilepsy','headache','migraine','neuropathy','mri','eeg','dementia','alzheimer','tremor','parkinson','reflexes','cranial','spinal'],
        'Orthopedics':  ['bone','fracture','joint','ligament','tendon','arthritis','osteoarthritis','spine','knee','hip','shoulder','acl','meniscus','surgery','cast','rehabilitation','sprain'],
        'Radiology':    ['xray','ct scan','mri','ultrasound','radiograph','imaging','contrast','lesion','tumor','cyst','opacity','density','shadow','echogenic','mammogram','biopsy'],
        'Dermatology':  ['skin','rash','lesion','melanoma','eczema','psoriasis','acne','biopsy','epidermis','dermis','erythema','pruritus','mole','carcinoma','dermatitis','ulcer','wound'],
    }
    templates = [
        "Patient presents with {w1} and {w2}.",
        "The {w1} indicates possible {w2} issues.",
        "Examination of the {w1} reveals {w2}.",
        "History of {w1} requires monitoring for {w2}.",
        "Symptoms include severe {w1} and mild {w2}.",
        "Diagnosis confirmed {w1} related to {w2}.",
        "Treatment plan includes addressing the {w1} and {w2}.",
        "Follow-up for {w1} showed improvement in {w2}.",
    ]
    fluff = ["Patient is stable.","Vitals are normal.","Continue current medications.","Follow up in 2 weeks."]

    records = []
    for _ in range(3000):
        sp = random.choice(list(specialties.keys()))
        words = specialties[sp]
        sents = []
        for _ in range(random.randint(4, 8)):
            w1, w2 = random.sample(words, 2)
            sents.append(random.choice(templates).format(w1=w1, w2=w2))
        sents.append(random.choice(fluff))
        random.shuffle(sents)
        records.append({'specialty': sp, 'transcription': ' '.join(sents)})

    df = pd.DataFrame(records)
    df.to_csv('medical_transcriptions.csv', index=False)

    if status_callback: status_callback("🔤 Tokenizing text…", 30)

    def _clean(text):
        if not isinstance(text, str): return ""
        text = text.lower()
        text = re.sub(r'[^a-z\s]', '', text)
        return re.sub(r'\s+', ' ', text).strip()

    df['clean'] = df['transcription'].apply(_clean)

    label_encoder = SKLabelEncoder()
    y = label_encoder.fit_transform(df['specialty'])

    MAX_VOCAB, MAX_LEN = 8000, 150
    tokenizer = KTokenizer(num_words=MAX_VOCAB, oov_token='<OOV>')
    tokenizer.fit_on_texts(df['clean'])
    X = kpad(tokenizer.texts_to_sequences(df['clean']), maxlen=MAX_LEN, padding='post', truncating='post')

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    if status_callback: status_callback("🧠 Building Self-Attention model…", 50)

    num_classes = len(label_encoder.classes_)
    model, _ = build_model(MAX_LEN, MAX_VOCAB, num_classes)

    if status_callback: status_callback("⚡ Training model (this takes ~60 s)…", 60)

    model.fit(X_train, y_train, epochs=6, batch_size=64,
              validation_data=(X_test, y_test), verbose=0)

    if status_callback: status_callback("💾 Saving artifacts…", 90)

    model.save('medical_attention_model.keras')
    with open('tokenizer.pkl', 'wb') as f: pickle.dump(tokenizer, f)
    with open('label_encoder.pkl', 'wb') as f: pickle.dump(label_encoder, f)
    with open('model_config.pkl', 'wb') as f:
        pickle.dump({'max_len': MAX_LEN, 'max_vocab_size': MAX_VOCAB}, f)

    if status_callback: status_callback("✅ Model ready!", 100)


@st.cache_resource
def load_artifacts():
    """Load model artifacts, auto-training with synthetic data if not present."""
    # ── Auto-train if missing ──
    if not os.path.exists('medical_attention_model.keras'):
        prog_placeholder = st.empty()
        bar_placeholder  = st.empty()

        def _update(msg, pct):
            prog_placeholder.markdown(f"""
            <div style="background:rgba(10,28,50,0.9);border:1px solid rgba(0,210,190,0.2);
                        border-radius:14px;padding:1.4rem 1.8rem;margin-bottom:0.8rem;">
                <div style="color:#00d2be;font-weight:700;font-size:1rem;margin-bottom:0.6rem;">🧬 First-Launch Setup</div>
                <div style="color:#8aafd4;font-size:0.9rem;margin-bottom:0.8rem;">{msg}</div>
                <div style="height:8px;background:rgba(255,255,255,0.06);border-radius:999px;overflow:hidden;">
                    <div style="width:{pct}%;height:100%;background:linear-gradient(90deg,#00d2be,#4fc3f7);
                                border-radius:999px;transition:width 0.4s;"></div>
                </div>
                <div style="color:#4a7090;font-size:0.75rem;margin-top:0.4rem;">{pct}% complete</div>
            </div>
            """, unsafe_allow_html=True)

        _update("Starting up…", 5)
        _run_auto_train(status_callback=_update)
        prog_placeholder.empty()
        bar_placeholder.empty()
        st.cache_resource.clear()   # reload cleanly

    # ── Load from disk ──
    with open('tokenizer.pkl', 'rb') as f:
        tokenizer = pickle.load(f)
    with open('label_encoder.pkl', 'rb') as f:
        label_encoder = pickle.load(f)
    with open('model_config.pkl', 'rb') as f:
        config = pickle.load(f)

    num_classes = len(label_encoder.classes_)
    _, attention_model = build_model(config['max_len'], config['max_vocab_size'], num_classes)
    trained_model = load_model(
        'medical_attention_model.keras',
        custom_objects={'PositionalEncoding': PositionalEncoding}
    )
    attention_model.set_weights(trained_model.get_weights())
    return attention_model, tokenizer, label_encoder, config

# ─────────────────────────────────────────────
#  PDF REPORT  (dark‑themed info)
# ─────────────────────────────────────────────
def create_pdf_report(report_text, prediction, confidence, top_words):
    pdf = FPDF()
    pdf.add_page()

    # Header bar
    pdf.set_fill_color(5, 13, 26)
    pdf.rect(0, 0, 210, 40, 'F')

    pdf.set_font("Arial", size=20, style='B')
    pdf.set_text_color(0, 210, 190)
    pdf.cell(200, 20, "IntelliMed", ln=False, align='C')
    pdf.ln(10)
    pdf.set_font("Arial", size=10)
    pdf.set_text_color(140, 170, 210)
    pdf.cell(200, 8, "AI-Powered Healthcare NLP Report", ln=True, align='C')
    pdf.ln(10)

    pdf.set_draw_color(0, 210, 190)
    pdf.set_line_width(0.5)
    pdf.line(15, 45, 195, 45)
    pdf.ln(6)

    # Result summary
    pdf.set_font("Arial", size=11, style='B')
    pdf.set_text_color(74, 85, 104)
    pdf.cell(60, 9, "Predicted Specialty:", border=0)
    pdf.set_font("Arial", size=11)
    pdf.set_text_color(0, 160, 145)
    pdf.cell(0, 9, prediction, ln=True)

    pdf.set_font("Arial", size=11, style='B')
    pdf.set_text_color(74, 85, 104)
    pdf.cell(60, 9, "Confidence Score:", border=0)
    pdf.set_font("Arial", size=11)
    pdf.set_text_color(56, 161, 105)
    pdf.cell(0, 9, f"{confidence:.2f}%", ln=True)

    pdf.ln(4)
    pdf.set_draw_color(200, 200, 200)
    pdf.set_line_width(0.2)
    pdf.line(15, pdf.get_y(), 195, pdf.get_y())
    pdf.ln(5)

    # Key indicators
    pdf.set_font("Arial", size=12, style='B')
    pdf.set_text_color(26, 54, 93)
    pdf.cell(0, 9, "Key Diagnostic Indicators", ln=True)
    pdf.set_font("Arial", size=10)
    pdf.set_text_color(50, 50, 50)
    pdf.multi_cell(0, 7, ", ".join(top_words))

    pdf.ln(4)
    pdf.set_draw_color(200, 200, 200)
    pdf.line(15, pdf.get_y(), 195, pdf.get_y())
    pdf.ln(5)

    # Transcription
    pdf.set_font("Arial", size=12, style='B')
    pdf.set_text_color(26, 54, 93)
    pdf.cell(0, 9, "Original Transcription", ln=True)
    pdf.set_font("Arial", size=9)
    pdf.set_text_color(60, 60, 60)
    pdf.multi_cell(0, 6, report_text[:3000])  # cap to avoid huge PDFs

    return pdf.output(dest='S').encode('latin1')

# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────
def render_kpi(icon, value, label):
    return f"""
    <div class="kpi-card">
        <div class="kpi-icon">{icon}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-label">{label}</div>
    </div>"""

def conf_bar(confidence):
    pct = min(int(confidence), 100)
    return f"""
    <div class="conf-bar-track">
        <div class="conf-bar-fill" style="width:{pct}%"></div>
    </div>"""

# ─────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sidebar-logo">
        <span class="logo-icon">🧬</span>
        <h2>IntelliMed</h2>
        <p>Healthcare NLP Platform</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    menu = st.radio(
        "Navigation",
        [
            "🔬 AI Report Analyzer",
            "📊 Dataset Analytics",
            "🧠 Model Introspection",
        ],
        label_visibility="collapsed",
    )

    st.markdown("<hr>", unsafe_allow_html=True)

    st.markdown("""
    <div style="padding: 0 0.5rem;">
        <p style="font-size:0.78rem; color:#2d5a7a; text-transform:uppercase; letter-spacing:1.5px; margin-bottom:0.8rem;">Architecture</p>
        <div style="display:flex; flex-direction:column; gap:0.4rem;">
            <div style="display:flex; align-items:center; gap:0.5rem; font-size:0.82rem; color:#4a7090;">
                <span style="color:#00d2be;">▸</span> Embedding + Positional Encoding
            </div>
            <div style="display:flex; align-items:center; gap:0.5rem; font-size:0.82rem; color:#4a7090;">
                <span style="color:#00d2be;">▸</span> Multi-Head Self-Attention
            </div>
            <div style="display:flex; align-items:center; gap:0.5rem; font-size:0.82rem; color:#4a7090;">
                <span style="color:#00d2be;">▸</span> Layer Normalization
            </div>
            <div style="display:flex; align-items:center; gap:0.5rem; font-size:0.82rem; color:#4a7090;">
                <span style="color:#00d2be;">▸</span> Dense Classifier
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="version-badge">v2.0 · SELF-ATTENTION NLP</div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  LOAD ARTIFACTS
# ─────────────────────────────────────────────
attention_model, tokenizer, label_encoder, config = load_artifacts()

if attention_model is None:
    st.markdown("""
    <div class="page-header">
        <h1>🧬 IntelliMed</h1>
        <p>AI-Powered Healthcare NLP Platform</p>
    </div>
    """, unsafe_allow_html=True)
    st.error("⚠️  Model artifacts not found. Run `python train.py` first to train the model.", icon="🚫")
    st.info("**Quick Start:**\n1. Download `mtsamples.csv` from [Kaggle](https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions)\n2. Place it in this directory\n3. Run `python train.py`\n4. Relaunch the app", icon="ℹ️")
    st.stop()

# ═════════════════════════════════════════════
#  PAGE: AI REPORT ANALYZER
# ═════════════════════════════════════════════
if menu == "🔬 AI Report Analyzer":
    st.markdown("""
    <div class="page-header">
        <h1>🔬 AI Report Analyzer</h1>
        <p>Upload or paste a clinical transcription — our self-attention model classifies the medical specialty and explains its reasoning.</p>
    </div>
    """, unsafe_allow_html=True)

    col_input, col_result = st.columns([1.4, 1], gap="large")

    with col_input:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">📋 Clinical Input</div>', unsafe_allow_html=True)

        input_method = st.radio(
            "Input method",
            ["✏️ Type / Paste", "📁 Upload .txt"],
            horizontal=True,
            label_visibility="collapsed",
        )

        report_text = ""
        if input_method == "✏️ Type / Paste":
            report_text = st.text_area(
                "Report Text",
                placeholder="Paste the medical transcription here…\n\nExample: Patient is a 54-year-old male presenting with chest pain radiating to the left arm. EKG reveals ST elevation. Troponin elevated...",
                height=280,
                label_visibility="collapsed",
            )
        else:
            uploaded = st.file_uploader("Upload", type=["txt"], label_visibility="collapsed")
            if uploaded:
                report_text = uploaded.read().decode("utf-8")
                st.text_area("Preview", value=report_text, height=280, disabled=True, label_visibility="collapsed")

        analyze_btn = st.button("⚡ Analyze Transcription", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # Sample reports for quick demo
        st.markdown('<div class="glass-card" style="padding:1.2rem 1.8rem;">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">🎯 Quick Demo Samples</div>', unsafe_allow_html=True)
        samples = {
            "Cardiology": "Patient is a 62-year-old male presenting with chest pain radiating to the jaw and left arm. EKG shows ST elevation in leads II, III, and aVF. Troponin I elevated at 4.2 ng/mL. History of hypertension and atrial fibrillation. Echocardiogram reveals mild mitral valve regurgitation. Recommend coronary angiography.",
            "Neurology": "Patient is a 45-year-old female with sudden onset severe headache and right-sided weakness. MRI brain shows acute ischemic stroke in left MCA territory. EEG performed given prior seizure history. Neurology consulted. Patient has history of migraine and epilepsy. Started on anticoagulation therapy.",
            "Orthopedics": "Patient sustained a closed fracture of the right distal femur following a fall. X-ray confirms comminuted fracture with joint involvement. Orthopedic evaluation recommends surgical fixation. Physical therapy to begin post-operatively. History of osteoarthritis in both knees. ACL reconstruction 10 years ago.",
        }
        selected_sample = st.selectbox("Load a sample:", ["— select —"] + list(samples.keys()), label_visibility="collapsed")
        if selected_sample != "— select —":
            st.caption(f"Sample loaded: {selected_sample}. Click **Analyze** above.")
            report_text = samples[selected_sample]
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Run inference ──
    if analyze_btn and report_text.strip():
        with st.spinner("🧠 Neural network processing…"):
            cleaned = clean_text(report_text)
            seq = tokenizer.texts_to_sequences([cleaned])
            padded = pad_sequences(seq, maxlen=config['max_len'], padding='post', truncating='post')

            pred_probs, attention_scores = attention_model.predict(padded)
            pred_idx = np.argmax(pred_probs[0])
            confidence = pred_probs[0][pred_idx] * 100
            prediction_label = label_encoder.inverse_transform([pred_idx])[0]

            avg_attention = np.mean(attention_scores[0], axis=0)
            word_importance = np.sum(avg_attention, axis=0)
            words = cleaned.split()[:config['max_len']]

            importance_dict = {w: word_importance[i] for i, w in enumerate(words) if i < config['max_len']}
            sorted_words = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
            top_words = [w[0] for w in sorted_words[:10]]

        with col_result:
            st.markdown('<div class="result-panel">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">🩺 Diagnosis Result</div>', unsafe_allow_html=True)

            # Specialty
            st.markdown(f'<div class="specialty-badge">🏥 {prediction_label}</div>', unsafe_allow_html=True)

            # Confidence
            st.markdown(f"""
            <div style="margin-bottom:1.2rem;">
                <div style="font-size:0.8rem; color:#4a7090; font-weight:600; text-transform:uppercase; letter-spacing:1px; margin-bottom:0.2rem;">Confidence Score</div>
                {conf_bar(confidence)}
                <div style="font-size:1.3rem; font-weight:800; color:#00d2be; margin-top:0.2rem;">{confidence:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)

            # All class probabilities
            st.markdown('<div style="font-size:0.8rem; color:#4a7090; font-weight:600; text-transform:uppercase; letter-spacing:1px; margin-bottom:0.5rem;">All Class Probabilities</div>', unsafe_allow_html=True)
            for i, cls in enumerate(label_encoder.classes_):
                prob = pred_probs[0][i] * 100
                bar_w = int(prob)
                color = "#00d2be" if i == pred_idx else "#1a3a5c"
                st.markdown(f"""
                <div style="display:flex; align-items:center; gap:0.5rem; margin-bottom:0.35rem; font-size:0.82rem;">
                    <span style="width:100px; color:#8aafd4; font-weight:500; flex-shrink:0;">{cls}</span>
                    <div style="flex:1; height:7px; background:rgba(255,255,255,0.05); border-radius:999px; overflow:hidden;">
                        <div style="width:{bar_w}%; height:100%; background:{color}; border-radius:999px;"></div>
                    </div>
                    <span style="width:42px; text-align:right; color:#5f8ab0; font-weight:600;">{prob:.1f}%</span>
                </div>
                """, unsafe_allow_html=True)

            # Key diagnostic words
            st.markdown('<br><div class="section-title">🔑 Key Indicators</div>', unsafe_allow_html=True)
            chips = "".join(f'<span class="chip">{w}</span>' for w in top_words)
            st.markdown(chips, unsafe_allow_html=True)

            # Download PDF
            pdf_bytes = create_pdf_report(report_text, prediction_label, confidence, top_words)
            b64 = base64.b64encode(pdf_bytes).decode('latin1')
            st.markdown(
                f'<a href="data:application/pdf;base64,{b64}" download="IntelliMed_Report.pdf" class="dl-btn">📄 Download PDF Report</a>',
                unsafe_allow_html=True,
            )
            st.markdown("</div>", unsafe_allow_html=True)

        # ── Attention heatmap ──
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-title">🔭 Diagnostic Explainability — Self-Attention Map</div>', unsafe_allow_html=True)
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("The heatmap shows **which word pairs the model focused on** when deciding the specialty. Brighter cells = stronger attention between those tokens.", unsafe_allow_html=False)
        st.markdown("<br>", unsafe_allow_html=True)

        trim = min(len(words), 25)
        if trim > 1:
            trim_att = avg_attention[:trim, :trim]
            trim_words = words[:trim]
            fig, ax = plt.subplots(figsize=(11, 7))
            sns.heatmap(
                trim_att, xticklabels=trim_words, yticklabels=trim_words,
                cmap=sns.color_palette("mako", as_cmap=True),
                ax=ax, square=True, linewidths=0.3, linecolor="#0a1f35",
                cbar_kws={"shrink": 0.7, "label": "Attention Weight"},
            )
            ax.set_title("Self-Attention Weight Map", color=TEAL, fontsize=13, pad=14, fontweight="bold")
            plt.xticks(rotation=45, ha='right', fontsize=9)
            plt.yticks(rotation=0, fontsize=9)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
        else:
            st.warning("Not enough tokens to render attention map (need > 1 word).")
        st.markdown("</div>", unsafe_allow_html=True)

        # ── Word importance bar ──
        st.markdown('<div class="section-title">📈 Word Importance Ranking</div>', unsafe_allow_html=True)
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        top_n = sorted_words[:15]
        w_names = [x[0] for x in top_n][::-1]
        w_vals  = [float(x[1]) for x in top_n][::-1]
        fig2, ax2 = plt.subplots(figsize=(9, 5))
        colors = [TEAL if i >= len(w_names) - 3 else BLUE for i in range(len(w_names))]
        bars = ax2.barh(w_names, w_vals, color=colors, height=0.6)
        ax2.set_xlabel("Cumulative Attention Score", fontsize=9)
        ax2.set_title("Diagnostic Word Importance (top 15)", color=TEAL, fontsize=11, fontweight="bold", pad=10)
        ax2.spines[['top', 'right', 'left']].set_visible(False)
        for bar, val in zip(bars, w_vals):
            ax2.text(bar.get_width() + max(w_vals) * 0.01, bar.get_y() + bar.get_height() / 2,
                     f"{val:.3f}", va='center', fontsize=8, color="#5f8ab0")
        fig2.tight_layout()
        st.pyplot(fig2, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    elif analyze_btn and not report_text.strip():
        st.warning("Please enter or upload a medical transcription first.")

# ═════════════════════════════════════════════
#  PAGE: DATASET ANALYTICS
# ═════════════════════════════════════════════
elif menu == "📊 Dataset Analytics":
    st.markdown("""
    <div class="page-header">
        <h1>📊 Dataset Analytics</h1>
        <p>Explore specialty distribution, vocabulary metrics, and report statistics from the Medical Transcriptions dataset.</p>
    </div>
    """, unsafe_allow_html=True)

    csv_file = 'mtsamples.csv' if os.path.exists('mtsamples.csv') else \
               'medical_transcriptions.csv' if os.path.exists('medical_transcriptions.csv') else None

    if csv_file is None:
        st.error("No dataset CSV found (`mtsamples.csv` or `medical_transcriptions.csv`).")
        st.info("Run `python generate_data.py` to create a synthetic dataset, or download `mtsamples.csv` from [Kaggle](https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions).")
    else:
        col_name = 'medical_specialty' if 'mtsamples' in csv_file else 'specialty'
        df = pd.read_csv(csv_file).dropna(subset=['transcription', col_name])

        # KPI cards
        vocab_size = len(tokenizer.word_index) if tokenizer else "N/A"
        avg_len = int(df['transcription'].apply(lambda x: len(str(x).split())).mean())

        st.markdown(f"""
        <div class="kpi-row">
            {render_kpi("📄", f"{len(df):,}", "Total Reports")}
            {render_kpi("🏥", str(df[col_name].nunique()), "Specialties")}
            {render_kpi("📖", f"{vocab_size:,}" if isinstance(vocab_size, int) else vocab_size, "Unique Terms")}
        </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns(2, gap="large")

        with col1:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">🏥 Specialty Distribution (Top 10)</div>', unsafe_allow_html=True)
            top_spec = df[col_name].value_counts().head(10)
            fig, ax = plt.subplots(figsize=(7, 5))
            palette = sns.color_palette("mako", len(top_spec))
            bars = ax.barh(top_spec.index[::-1], top_spec.values[::-1], color=palette, height=0.65)
            ax.set_xlabel("Number of Reports", fontsize=9)
            ax.spines[['top', 'right', 'left']].set_visible(False)
            ax.set_title("Top 10 Medical Specialties", color=TEAL, fontsize=11, fontweight="bold", pad=10)
            for bar, val in zip(bars, top_spec.values[::-1]):
                ax.text(val + max(top_spec.values) * 0.01, bar.get_y() + bar.get_height() / 2,
                        str(val), va='center', fontsize=8, color="#5f8ab0")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with col2:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">📖 Medical Vocabulary Builder (Top 50 Terms)</div>', unsafe_allow_html=True)
            if tokenizer and hasattr(tokenizer, 'word_counts'):
                word_df = pd.DataFrame.from_dict(tokenizer.word_counts, orient='index', columns=['Frequency'])
                word_df = word_df.sort_values('Frequency', ascending=False).head(50)
                word_df.index.name = "Medical Term"
                st.dataframe(word_df, use_container_width=True, height=380)
            else:
                # fallback: count words manually
                all_words = " ".join(df['transcription'].fillna("").astype(str)).lower().split()
                top_words = Counter(all_words).most_common(50)
                wdf = pd.DataFrame(top_words, columns=["Medical Term", "Frequency"]).set_index("Medical Term")
                st.dataframe(wdf, use_container_width=True, height=380)
            st.markdown("</div>", unsafe_allow_html=True)

        # Report length distribution
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">📏 Report Length Distribution</div>', unsafe_allow_html=True)
        df['word_count'] = df['transcription'].apply(lambda x: len(str(x).split()))
        fig3, ax3 = plt.subplots(figsize=(12, 3.5))
        ax3.hist(df['word_count'].clip(upper=2000), bins=60, color=TEAL, alpha=0.75, edgecolor="#050d1a")
        ax3.axvline(df['word_count'].median(), color=PURPLE, linestyle='--', linewidth=1.5, label=f"Median: {int(df['word_count'].median())} words")
        ax3.set_xlabel("Words per Report", fontsize=9)
        ax3.set_ylabel("Count", fontsize=9)
        ax3.set_title("Distribution of Report Lengths", color=TEAL, fontsize=11, fontweight="bold", pad=10)
        ax3.spines[['top', 'right']].set_visible(False)
        ax3.legend(fontsize=9)
        fig3.tight_layout()
        st.pyplot(fig3, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

# ═════════════════════════════════════════════
#  PAGE: MODEL INTROSPECTION
# ═════════════════════════════════════════════
elif menu == "🧠 Model Introspection":
    st.markdown("""
    <div class="page-header">
        <h1>🧠 Model Introspection</h1>
        <p>Visualize the inner workings of the custom Self-Attention architecture — positional encodings, embedding geometry, and architecture summary.</p>
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["🌊 Positional Encoding", "🏗️ Architecture", "📐 Embedding Space"])

    with tab1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">🌊 Sinusoidal Positional Encoding Heatmap</div>', unsafe_allow_html=True)
        st.markdown("""
        Positional encoding uses **sinusoidal waves** of different frequencies to encode the position of each token in the sequence.  
        Each row = a token position; each column = an embedding dimension. The wave pattern allows the model to learn relative positions.
        """)
        st.markdown("<br>", unsafe_allow_html=True)

        pe_layer = PositionalEncoding(
            sequence_length=config['max_len'],
            vocab_size=config['max_vocab_size'],
            embed_dim=128,
        )
        _ = pe_layer(tf.zeros((1, config['max_len'])))
        pe_weights = pe_layer.pe.numpy()

        fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [2, 1]})

        # Full heatmap
        im = axes[0].imshow(pe_weights, aspect='auto', cmap='mako', interpolation='nearest')
        axes[0].set_title("Full Positional Encoding Matrix", color=TEAL, fontsize=11, fontweight="bold", pad=10)
        axes[0].set_xlabel("Embedding Dimension", fontsize=9)
        axes[0].set_ylabel("Token Position", fontsize=9)
        plt.colorbar(im, ax=axes[0], shrink=0.7, label="Encoding Amplitude")

        # Line plot for selected positions
        for pos in [0, 10, 30, 60, 100]:
            if pos < len(pe_weights):
                axes[1].plot(pe_weights[pos, :64], label=f"pos={pos}", linewidth=1.5)
        axes[1].set_title("Encoding Waveform (first 64 dims)", color=TEAL, fontsize=11, fontweight="bold", pad=10)
        axes[1].set_xlabel("Embedding Dimension", fontsize=9)
        axes[1].set_ylabel("Amplitude", fontsize=9)
        axes[1].legend(fontsize=8)
        axes[1].spines[['top', 'right']].set_visible(False)

        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # Sentence vs token position explanation
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">📍 Sentence vs. Token Position Insight</div>', unsafe_allow_html=True)
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("""
            **Token Position** (x-axis): The index of a word within the sentence.  
            Each position gets a unique encoding vector so the model knows *where* a word appears.
            """)
        with col_b:
            st.markdown("""
            **Embedding Dimension** (y-axis): The 128-dimensional latent space.  
            Even dimensions use `sin`, odd dimensions use `cos` at different frequencies.
            """)
        st.markdown("</div>", unsafe_allow_html=True)

    with tab2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">🏗️ Model Architecture Summary</div>', unsafe_allow_html=True)

        layers_info = [
            ("Input",               f"shape=(None, {config['max_len']})",           "—"),
            ("PositionalEncoding",  f"(seq={config['max_len']}, vocab={config['max_vocab_size']}, dim=128)", "Trainable"),
            ("MultiHeadAttention",  "num_heads=4, key_dim=128",                    "Trainable"),
            ("Add + LayerNorm",     "epsilon=1e-6",                                "Trainable"),
            ("GlobalAvgPool1D",     "—",                                           "—"),
            ("Dropout",             "rate=0.2",                                    "—"),
            ("Dense",               "units=64, activation=relu",                   "Trainable"),
            ("Dense (output)",      f"units={len(label_encoder.classes_)}, softmax", "Trainable"),
        ]

        header_html = """
        <table style="width:100%; border-collapse:collapse; font-size:0.88rem;">
          <thead>
            <tr style="border-bottom:1px solid rgba(0,210,190,0.2);">
              <th style="text-align:left; padding:0.6rem 0.8rem; color:#00d2be; font-weight:700;">#</th>
              <th style="text-align:left; padding:0.6rem 0.8rem; color:#00d2be; font-weight:700;">Layer</th>
              <th style="text-align:left; padding:0.6rem 0.8rem; color:#00d2be; font-weight:700;">Config</th>
              <th style="text-align:left; padding:0.6rem 0.8rem; color:#00d2be; font-weight:700;">Status</th>
            </tr>
          </thead>
          <tbody>
        """
        rows_html = ""
        for i, (name, cfg, status) in enumerate(layers_info):
            bg = "rgba(0,210,190,0.04)" if i % 2 == 0 else "transparent"
            status_color = "#00d2be" if status == "Trainable" else "#4a7090"
            rows_html += (
                f'<tr style="border-bottom:1px solid rgba(0,210,190,0.07); background:{bg};">'
                f'<td style="padding:0.55rem 0.8rem; color:#4a7090; font-weight:600; font-family:monospace;">{i+1}</td>'
                f'<td style="padding:0.55rem 0.8rem; color:#c8d8f0; font-weight:600;">{name}</td>'
                f'<td style="padding:0.55rem 0.8rem; color:#5f8ab0; font-family:monospace; font-size:0.8rem;">{cfg}</td>'
                f'<td style="padding:0.55rem 0.8rem; color:{status_color}; font-weight:600;">{status}</td>'
                f'</tr>'
            )
        st.markdown(header_html + rows_html + "</tbody></table>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # ── Architecture flow diagram (Matplotlib — avoids HTML string bugs) ──
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">🔁 Data Flow Diagram</div>', unsafe_allow_html=True)

        flow_steps = [
            ("📥 Input\nToken IDs",       f"(batch, {config['max_len']})"),
            ("🔢 Positional\nEncoding",    f"(batch, {config['max_len']}, 128)"),
            ("🎯 Multi-Head\nAttention",   f"(batch, {config['max_len']}, 128)"),
            ("➕ Residual +\nLayerNorm",   f"(batch, {config['max_len']}, 128)"),
            ("📉 GlobalAvg\nPool1D",       "(batch, 128)"),
            ("🔵 Dense\nReLU",             "(batch, 64)"),
            ("🏥 Softmax\nSpecialty",      f"(batch, {len(label_encoder.classes_)})"),
        ]

        n = len(flow_steps)
        fig_flow, ax_flow = plt.subplots(figsize=(13, 3.2))
        ax_flow.set_xlim(-0.5, n - 0.5)
        ax_flow.set_ylim(-1, 1)
        ax_flow.axis("off")
        fig_flow.patch.set_facecolor("#071422")
        ax_flow.set_facecolor("#071422")

        box_colors   = ["#0a2540","#0d2f4e","#0a3550","#0d3a58","#0a2f4a","#0a2540","#083040"]
        border_colors = [TEAL, TEAL, BLUE, BLUE, PURPLE, BLUE, TEAL]

        for idx, ((label, shape), bc, brd) in enumerate(zip(flow_steps, box_colors, border_colors)):
            rect = plt.Rectangle((idx - 0.44, -0.70), 0.88, 1.40,
                                  facecolor=bc, edgecolor=brd, linewidth=1.8,
                                  zorder=2, clip_on=False)
            ax_flow.add_patch(rect)
            ax_flow.text(idx, 0.22, label, ha="center", va="center",
                         fontsize=7.8, color="#c8d8f0", fontweight="bold",
                         zorder=3, multialignment="center")
            ax_flow.text(idx, -0.50, shape, ha="center", va="center",
                         fontsize=6.5, color="#4a7090", fontfamily="monospace",
                         zorder=3, multialignment="center")
            if idx < n - 1:
                ax_flow.annotate(
                    "", xy=(idx + 0.60, 0), xytext=(idx + 0.44, 0),
                    arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.6, mutation_scale=14),
                    zorder=4,
                )

        fig_flow.tight_layout(pad=0.3)
        st.pyplot(fig_flow, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with tab3:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">📐 Embedding Geometry (Positional Space)</div>', unsafe_allow_html=True)
        st.markdown("A 2D projection of selected token positions in embedding space, demonstrating the smooth geometry created by sinusoidal encoding.")

        pe_2d = pe_weights[:80:4, :2]  # every 4th position, first 2 dims
        positions = list(range(0, 80, 4))
        fig4, ax4 = plt.subplots(figsize=(9, 5))
        scatter = ax4.scatter(pe_2d[:, 0], pe_2d[:, 1],
                              c=positions, cmap='mako', s=90, zorder=3, alpha=0.85)
        for i, pos in enumerate(positions):
            if i < len(pe_2d):
                ax4.annotate(str(pos), (pe_2d[i, 0], pe_2d[i, 1]),
                             fontsize=7, color="#5f8ab0", ha='center', va='bottom',
                             xytext=(0, 6), textcoords='offset points')
        ax4.plot(pe_2d[:, 0], pe_2d[:, 1], color=TEAL, linewidth=0.8, alpha=0.4)
        plt.colorbar(scatter, ax=ax4, label="Token Position")
        ax4.set_title("2D Projection of Positional Encodings (dim 0 vs dim 1)", color=TEAL, fontsize=11, fontweight="bold")
        ax4.set_xlabel("Dimension 0 (sin)")
        ax4.set_ylabel("Dimension 1 (cos)")
        ax4.spines[['top', 'right']].set_visible(False)
        fig4.tight_layout()
        st.pyplot(fig4, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
