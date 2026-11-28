import streamlit as st
import pandas as pd
import joblib

# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="Diamond Price Predictor",
    page_icon="💎",
    layout="wide"
)

# =========================
# LOAD MODEL FILES
# =========================

model = joblib.load("knn_model.pkl")
scaler = joblib.load("scaler.pkl")
oe = joblib.load("ordinal_encoder.pkl")

# =========================
# CUSTOM CSS
# =========================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Poppins', sans-serif;
}

/* ---------- Background ---------- */
.stApp {
    background:
        radial-gradient(circle at 15% 10%, rgba(56,189,248,0.18), transparent 35%),
        radial-gradient(circle at 85% 20%, rgba(139,92,246,0.18), transparent 35%),
        radial-gradient(circle at 50% 100%, rgba(59,130,246,0.12), transparent 40%),
        #0b1120;
}

[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }

.block-container {
    max-width: 1100px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}

/* ---------- Header ---------- */
.main-title {
    text-align: center;
    font-size: clamp(2.2rem, 5vw, 3.8rem);
    font-weight: 800;
    letter-spacing: -1px;
    line-height: 1.1;
    background: linear-gradient(90deg, #38bdf8 0%, #818cf8 50%, #c084fc 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.4rem;
}

.subtitle {
    text-align: center;
    color: #94a3b8;
    font-size: 1.05rem;
    font-weight: 400;
    margin-bottom: 1.8rem;
}

/* ---------- Hero image ---------- */
[data-testid="stImage"] img {
    height: 300px;
    width: 100%;
    object-fit: cover;
    border-radius: 24px;
    border: 1px solid rgba(148,163,184,0.25);
    box-shadow: 0 20px 50px rgba(0,0,0,0.45);
}

/* ---------- Metrics ---------- */
[data-testid="stMetric"] {
    background: rgba(30,41,59,0.6);
    border: 1px solid rgba(148,163,184,0.18);
    border-radius: 18px;
    padding: 18px 22px;
    backdrop-filter: blur(8px);
    transition: transform 0.2s ease, border-color 0.2s ease;
}
[data-testid="stMetric"]:hover {
    transform: translateY(-3px);
    border-color: rgba(56,189,248,0.6);
}
[data-testid="stMetricLabel"] p {
    color: #94a3b8 !important;
    font-size: 0.9rem;
}
[data-testid="stMetricValue"] {
    color: #f8fafc;
    font-weight: 700;
}

/* ---------- Section headings ---------- */
h2, h3, [data-testid="stHeading"] {
    color: #f1f5f9 !important;
    font-weight: 700 !important;
}

hr {
    border-color: rgba(148,163,184,0.18) !important;
}

/* ---------- Input labels ---------- */
.stApp label, .stApp [data-testid="stWidgetLabel"] p {
    color: #cbd5e1 !important;
    font-weight: 500;
    font-size: 0.95rem;
}

/* ---------- Number inputs ---------- */
[data-testid="stNumberInput"] > div > div {
    background: rgba(15,23,42,0.8);
    border: 1px solid rgba(148,163,184,0.25);
    border-radius: 12px;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}
[data-testid="stNumberInput"] > div > div:focus-within {
    border-color: #38bdf8;
    box-shadow: 0 0 0 3px rgba(56,189,248,0.2);
}
[data-testid="stNumberInput"] input {
    color: #f8fafc;
    font-weight: 500;
}
[data-testid="stNumberInput"] button {
    background: transparent;
    color: #94a3b8;
}
[data-testid="stNumberInput"] button:hover {
    color: #38bdf8;
    background: rgba(56,189,248,0.12);
}

/* ---------- Select box ---------- */
[data-baseweb="select"] > div {
    background: rgba(15,23,42,0.8);
    border: 1px solid rgba(148,163,184,0.25);
    border-radius: 12px;
    color: #f8fafc;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}
[data-baseweb="select"] > div:focus-within {
    border-color: #38bdf8;
    box-shadow: 0 0 0 3px rgba(56,189,248,0.2);
}
[data-baseweb="select"] svg { fill: #94a3b8; }

/* ---------- Button ---------- */
.stButton > button {
    width: 100%;
    height: 60px;
    border-radius: 16px;
    border: none;
    font-family: 'Poppins', sans-serif;
    font-size: 1.15rem;
    font-weight: 600;
    letter-spacing: 0.3px;
    color: white;
    background: linear-gradient(90deg, #8b5cf6, #3b82f6, #06b6d4);
    background-size: 200% 100%;
    background-position: 0% 0%;
    box-shadow: 0 10px 28px rgba(59,130,246,0.35);
    transition: background-position 0.4s ease, transform 0.15s ease, box-shadow 0.2s ease;
}
.stButton > button:hover {
    background-position: 100% 0%;
    color: white;
    border: none;
    transform: translateY(-2px);
    box-shadow: 0 14px 34px rgba(59,130,246,0.5);
}
.stButton > button:active {
    transform: translateY(0);
}
.stButton > button:focus-visible {
    outline: 3px solid rgba(56,189,248,0.5);
    outline-offset: 3px;
}

/* ---------- Result card ---------- */
.result-card {
    position: relative;
    overflow: hidden;
    margin-top: 1.5rem;
    padding: 40px 30px;
    border-radius: 26px;
    text-align: center;
    color: white;
    background: linear-gradient(135deg, #0891b2 0%, #3b82f6 55%, #7c3aed 100%);
    box-shadow: 0 24px 60px rgba(59,130,246,0.35);
    border: 1px solid rgba(255,255,255,0.2);
}
.result-card::before {
    content: "";
    position: absolute;
    top: -60%;
    right: -20%;
    width: 380px;
    height: 380px;
    background: radial-gradient(circle, rgba(255,255,255,0.28), transparent 65%);
    pointer-events: none;
}
.result-card h2 {
    font-size: 1.2rem;
    font-weight: 500;
    color: rgba(255,255,255,0.9) !important;
    margin: 0 0 6px;
    padding: 0;
}
.result-card h1 {
    font-size: clamp(2.8rem, 7vw, 4.5rem);
    font-weight: 800;
    letter-spacing: -1.5px;
    margin: 0 0 14px;
    padding: 0;
    color: white;
}
.result-card h3 {
    display: inline-block;
    margin: 0;
    padding: 8px 22px;
    font-size: 1.05rem;
    font-weight: 600;
    color: white !important;
    background: rgba(15,23,42,0.35);
    border: 1px solid rgba(255,255,255,0.25);
    border-radius: 999px;
}

/* ---------- Expander ---------- */
[data-testid="stExpander"] {
    background: rgba(30,41,59,0.55);
    border: 1px solid rgba(148,163,184,0.18) !important;
    border-radius: 18px;
    overflow: hidden;
}
[data-testid="stExpander"] summary {
    color: #f1f5f9;
    font-weight: 600;
}
[data-testid="stExpander"] p,
[data-testid="stExpander"] li {
    color: #cbd5e1;
}
[data-testid="stExpander"] h3 {
    color: #38bdf8 !important;
    font-size: 1.1rem;
    margin-top: 0.8rem;
}

/* ---------- Footer ---------- */
.footer {
    background: rgba(30,41,59,0.6);
    border: 1px solid rgba(148,163,184,0.18);
    border-radius: 22px;
    padding: 28px 20px;
    text-align: center;
    color: #cbd5e1;
    backdrop-filter: blur(8px);
}
.footer h2 {
    font-size: 1.4rem;
    font-weight: 700;
    color: #f8fafc !important;
    margin: 0 0 6px;
    padding: 0;
}
.footer p {
    margin: 2px 0;
    color: #94a3b8;
    font-size: 0.95rem;
}

@media (max-width: 700px) {
    [data-testid="stImage"] img { height: 200px; }
    .result-card { padding: 30px 18px; }
}

</style>
""", unsafe_allow_html=True)

# =========================
# HEADER
# =========================

st.markdown(
    "<h1 class='main-title'>💎 Diamond Price Prediction</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='subtitle'>Machine Learning Based Diamond Valuation System</div>",
    unsafe_allow_html=True
)

st.image(
    "https://images.unsplash.com/photo-1615655114867-d3f0f8f6f1f9?w=1200",
    use_container_width=True
)

st.write("")

# =========================
# METRICS
# =========================

c1, c2, c3 = st.columns(3)

with c1:
    st.metric("💎 Dataset", "54,000+")

with c2:
    st.metric("🤖 Algorithm", "KNN")

with c3:
    st.metric("📊 Features", "5")

st.divider()

# =========================
# INPUT SECTION
# =========================

st.subheader("Enter Diamond Details")

col1, col2 = st.columns(2)

with col1:

    carat = st.number_input(
        "💠 Carat",
        min_value=0.1,
        value=0.5,
        step=0.1
    )

    depth = st.number_input(
        "📏 Depth",
        value=61.5
    )

with col2:

    table = st.number_input(
        "📈 Table",
        value=57.0
    )

    y = st.number_input(
        "📐 Width (Y)",
        value=4.25
    )

clarity = st.selectbox(
    "✨ Clarity",
    ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]
)

st.write("")

# =========================
# PREDICTION
# =========================

if st.button("🔮 Predict Diamond Price"):

    input_data = pd.DataFrame({
        "carat": [carat],
        "depth": [depth],
        "table": [table],
        "y": [y]
    })

    input_scaled = scaler.transform(input_data)

    input_encoded = oe.transform([[clarity]])

    input_variable = pd.DataFrame({
        "carat": [input_scaled[0, 0]],
        "clarity": [input_encoded[0, 0]],
        "depth": [input_scaled[0, 1]],
        "table": [input_scaled[0, 2]],
        "y": [input_scaled[0, 3]]
    })

    prediction = model.predict(input_variable)

    price = prediction[0]

    if price < 5000:
        category = "🟢 Budget Diamond"
    elif price < 15000:
        category = "🟡 Premium Diamond"
    else:
        category = "🔴 Luxury Diamond"

    st.markdown(
        f"""
        <div class="result-card">
            <h2>💰 Estimated Diamond Price</h2>
            <h1>${price:,.2f}</h1>
            <h3>{category}</h3>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.balloons()

# =========================
# PROJECT DETAILS
# =========================

st.divider()

with st.expander("📖 About This Project"):

    st.markdown("""
### Features
- Carat
- Clarity
- Depth
- Table
- Width (Y)

### Machine Learning Techniques
- KNN Regression
- Ordinal Encoding
- Standard Scaling

### Tech Stack
- Python
- Streamlit
- Pandas
- Scikit-Learn
- Joblib
""")

# =========================
# FOOTER
# =========================

st.write("")
st.divider()

st.markdown("""
<div class='footer'>
<h2>💎 Diamond Price Prediction System</h2>
<p>Built with Streamlit & Machine Learning</p>
<p>🚀 Developed by Vivekananda Reddy</p>
</div>
""", unsafe_allow_html=True)
