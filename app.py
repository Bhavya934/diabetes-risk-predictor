import streamlit as st
import joblib
import numpy as np
import os

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Diabetes Risk Predictor",
    page_icon="🩺",
    layout="centered"
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Serif+Display&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.main {
    background: #0f1117;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 720px;
}

/* Header */
.header-title {
    font-family: 'DM Serif Display', serif;
    font-size: 2.4rem;
    color: #ffffff;
    margin-bottom: 0.2rem;
    line-height: 1.1;
}

.header-sub {
    font-size: 0.95rem;
    color: #8b8fa8;
    margin-bottom: 2rem;
    font-weight: 300;
}

/* Section label */
.section-label {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.15em;
    color: #4f8ef7;
    text-transform: uppercase;
    margin-bottom: 1rem;
    margin-top: 1.5rem;
}

/* Input helper text */
.helper {
    font-size: 0.78rem;
    color: #6b7280;
    margin-top: -0.8rem;
    margin-bottom: 0.5rem;
    font-style: italic;
}

/* Result cards */
.result-low {
    background: linear-gradient(135deg, #064e3b, #065f46);
    border: 1px solid #10b981;
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    margin-top: 1.5rem;
}

.result-moderate {
    background: linear-gradient(135deg, #78350f, #92400e);
    border: 1px solid #f59e0b;
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    margin-top: 1.5rem;
}

.result-high {
    background: linear-gradient(135deg, #7f1d1d, #991b1b);
    border: 1px solid #ef4444;
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    margin-top: 1.5rem;
}

.result-icon {
    font-size: 3rem;
    margin-bottom: 0.5rem;
}

.result-title {
    font-family: 'DM Serif Display', serif;
    font-size: 1.8rem;
    color: #ffffff;
    margin-bottom: 0.3rem;
}

.result-prob {
    font-size: 1rem;
    color: rgba(255,255,255,0.75);
    margin-bottom: 0.5rem;
}

.result-msg {
    font-size: 0.85rem;
    color: rgba(255,255,255,0.6);
    font-weight: 300;
}

/* Disclaimer */
.disclaimer {
    background: #1a1d2e;
    border-left: 3px solid #4f8ef7;
    border-radius: 0 8px 8px 0;
    padding: 0.8rem 1rem;
    font-size: 0.78rem;
    color: #8b8fa8;
    margin-top: 2rem;
    line-height: 1.5;
}

/* Divider */
.divider {
    border: none;
    border-top: 1px solid #1f2333;
    margin: 1.5rem 0;
}

/* Streamlit widget label override */
label {
    color: #d1d5db !important;
    font-size: 0.9rem !important;
    font-weight: 500 !important;
}

.stSlider > div > div > div > div {
    background: #4f8ef7 !important;
}

.stSelectbox > div > div {
    background: #1a1d2e !important;
    border-color: #2d3148 !important;
    color: #ffffff !important;
}

.stButton > button {
    width: 100%;
    background: linear-gradient(135deg, #4f8ef7, #6366f1);
    color: white;
    border: none;
    padding: 0.85rem 2rem;
    border-radius: 12px;
    font-size: 1rem;
    font-weight: 600;
    font-family: 'DM Sans', sans-serif;
    letter-spacing: 0.02em;
    cursor: pointer;
    transition: opacity 0.2s;
    margin-top: 1rem;
}

.stButton > button:hover {
    opacity: 0.9;
}
</style>
""", unsafe_allow_html=True)

# ── Load model ────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model  = joblib.load('diabetes_model.pkl')
    scaler = joblib.load('scaler.pkl')
    feature_names = joblib.load('feature_names.pkl')
    return model, scaler, feature_names

try:
    model, scaler, feature_names = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error(f"Could not load model files: {e}. Make sure diabetes_model.pkl, scaler.pkl, and feature_names.pkl are in the same folder.")

# ── Header ────────────────────────────────────────────────────
st.markdown('<div class="header-title">🩺 Diabetes Risk Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="header-sub">Enter your health details below to assess your diabetes risk using machine learning.</div>', unsafe_allow_html=True)
st.markdown('<hr class="divider">', unsafe_allow_html=True)

# ── Input Section ─────────────────────────────────────────────
st.markdown('<div class="section-label">Health Information</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    gen_hlth = st.selectbox(
        "General Health",
        options=[1, 2, 3, 4, 5],
        format_func=lambda x: {1:"1 — Excellent", 2:"2 — Very Good", 3:"3 — Good", 4:"4 — Fair", 5:"5 — Poor"}[x],
        index=2
    )
    st.markdown('<div class="helper">How would you rate your overall health?</div>', unsafe_allow_html=True)

    bmi = st.slider("BMI (Body Mass Index)", min_value=10.0, max_value=80.0, value=26.0, step=0.5)
    st.markdown('<div class="helper">Normal range: 18.5–24.9. Overweight: 25–29.9. Obese: 30+</div>', unsafe_allow_html=True)

    age = st.selectbox(
        "Age Group",
        options=list(range(1, 14)),
        format_func=lambda x: {
            1:"18–24", 2:"25–29", 3:"30–34", 4:"35–39", 5:"40–44",
            6:"45–49", 7:"50–54", 8:"55–59", 9:"60–64", 10:"65–69",
            11:"70–74", 12:"75–79", 13:"80+"
        }[x],
        index=6
    )
    st.markdown('<div class="helper">Select your age bracket</div>', unsafe_allow_html=True)

    high_bp = st.selectbox(
        "High Blood Pressure",
        options=[0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes"
    )
    st.markdown('<div class="helper">Have you been told you have high blood pressure?</div>', unsafe_allow_html=True)

with col2:
    high_chol = st.selectbox(
        "High Cholesterol",
        options=[0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes"
    )
    st.markdown('<div class="helper">Have you been told you have high cholesterol?</div>', unsafe_allow_html=True)

    phys_hlth = st.slider("Physical Health Issues (last 30 days)", min_value=0, max_value=30, value=0)
    st.markdown('<div class="helper">Days when physical health was not good in the past month</div>', unsafe_allow_html=True)

    income = st.selectbox(
        "Income Level",
        options=list(range(1, 9)),
        format_func=lambda x: {
            1:"< $10,000", 2:"$10,000–$15,000", 3:"$15,000–$20,000",
            4:"$20,000–$25,000", 5:"$25,000–$35,000", 6:"$35,000–$50,000",
            7:"$50,000–$75,000", 8:"> $75,000"
        }[x],
        index=4
    )
    st.markdown('<div class="helper">Annual household income range</div>', unsafe_allow_html=True)

    education = st.selectbox(
        "Education Level",
        options=list(range(1, 7)),
        format_func=lambda x: {
            1:"Never attended school", 2:"Elementary",
            3:"Some high school", 4:"High school graduate",
            5:"Some college", 6:"College graduate"
        }[x],
        index=4
    )
    st.markdown('<div class="helper">Highest level of education completed</div>', unsafe_allow_html=True)

# ── Predict ───────────────────────────────────────────────────
st.markdown('<hr class="divider">', unsafe_allow_html=True)

if st.button("Predict My Diabetes Risk"):
    if not model_loaded:
        st.error("Model not loaded. Please check the files.")
    else:
        # Dataset medians for the 13 unused features
        median_values = {
            'HighBP': high_bp,
            'HighChol': high_chol,
            'CholCheck': 1.0,
            'BMI': bmi,
            'Smoker': 0.0,
            'Stroke': 0.0,
            'HeartDiseaseorAttack': 0.0,
            'PhysActivity': 1.0,
            'Fruits': 1.0,
            'Veggies': 1.0,
            'HvyAlcoholConsump': 0.0,
            'AnyHealthcare': 1.0,
            'NoDocbcCost': 0.0,
            'GenHlth': gen_hlth,
            'MentHlth': 0.0,
            'PhysHlth': phys_hlth,
            'DiffWalk': 0.0,
            'Sex': 0.0,
            'Age': age,
            'Education': education,
            'Income': income
        }

        # Build input array in correct feature order
        input_array = np.array([[median_values[f] for f in feature_names]])

        # Scale and predict
        input_scaled = scaler.transform(input_array)
        probability  = model.predict_proba(input_scaled)[0][1]
        threshold    = 0.3
        prediction   = 1 if probability >= threshold else 0

        prob_pct = round(probability * 100, 1)

        # ── Result display ────────────────────────────────────
        if probability < 0.30:
            st.markdown(f"""
            <div class="result-low">
                <div class="result-icon">🟢</div>
                <div class="result-title">Low Risk</div>
                <div class="result-prob">Diabetes Probability: <strong>{prob_pct}%</strong></div>
                <div class="result-msg">Your indicators suggest a low risk of diabetes. Maintain your healthy lifestyle.</div>
            </div>
            """, unsafe_allow_html=True)

        elif probability < 0.60:
            st.markdown(f"""
            <div class="result-moderate">
                <div class="result-icon">🟡</div>
                <div class="result-title">Moderate Risk</div>
                <div class="result-prob">Diabetes Probability: <strong>{prob_pct}%</strong></div>
                <div class="result-msg">Some risk factors detected. Consider consulting a healthcare professional for a full screening.</div>
            </div>
            """, unsafe_allow_html=True)

        else:
            st.markdown(f"""
            <div class="result-high">
                <div class="result-icon">🔴</div>
                <div class="result-title">High Risk</div>
                <div class="result-prob">Diabetes Probability: <strong>{prob_pct}%</strong></div>
                <div class="result-msg">Multiple risk factors detected. Please consult a doctor for clinical testing as soon as possible.</div>
            </div>
            """, unsafe_allow_html=True)

# ── Disclaimer ────────────────────────────────────────────────
st.markdown("""
<div class="disclaimer">
    ⚕️ <strong>Medical Disclaimer:</strong> This tool is for educational purposes only and does not constitute medical advice.
    Predictions are based on a machine learning model trained on survey data and may not be accurate for all individuals.
    Always consult a qualified healthcare professional for diagnosis and treatment.
</div>
""", unsafe_allow_html=True)
