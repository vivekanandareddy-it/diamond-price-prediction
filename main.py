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

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --bg: #f5f7fa;
    --surface: #ffffff;
    --border: #e2e8f0;
    --text: #0f172a;
    --muted: #64748b;
    --accent: #1e40af;
    --accent-hover: #1e3a8a;
    --accent-soft: #eff4ff;
    --green: #15803d;
    --amber: #b45309;
    --red: #b91c1c;
}

html, body, [class*="css"], .stApp {
    font-family: 'Inter', sans-serif;
    color: var(--text);
}

.stApp { background: var(--bg); }

[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }

.block-container {
    max-width: 1080px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}

/* ---------- Header ---------- */
.main-title {
    font-size: 2.1rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--text);
    margin: 0;
    padding: 0;
}

.subtitle {
    color: var(--muted);
    font-size: 1.02rem;
    margin: 0.35rem 0 1.5rem;
}

/* ---------- Hero image ---------- */
[data-testid="stImage"] img {
    width: 100%;
    height: 240px;
    object-fit: cover;
    border-radius: 12px;
    border: 1px solid var(--border);
}

/* ---------- Metrics ---------- */
[data-testid="stMetric"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 20px;
}
[data-testid="stMetricLabel"] p {
    color: var(--muted) !important;
    font-size: 0.875rem;
    font-weight: 500;
}
[data-testid="stMetricValue"] {
    color: var(--text);
    font-weight: 700;
    font-size: 1.7rem;
}

/* ---------- Headings and dividers ---------- */
h2, h3, [data-testid="stHeading"] {
    color: var(--text) !important;
    font-weight: 600 !important;
    letter-spacing: -0.01em;
}
hr { border-color: var(--border) !important; }

/* ---------- Form panel ---------- */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--surface);
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    padding: 0.5rem 0.5rem 0.25rem;
}

/* ---------- Labels ---------- */
.stApp label, .stApp [data-testid="stWidgetLabel"] p {
    color: var(--text) !important;
    font-weight: 500;
    font-size: 0.9rem;
}

/* ---------- Number inputs ---------- */
[data-testid="stNumberInput"] > div > div {
    background: var(--surface);
    border: 1px solid #cbd5e1;
    border-radius: 8px;
}
[data-testid="stNumberInput"] > div > div:focus-within {
    border-color: var(--accent);
    box-shadow: 0 0 0 3px rgba(30,64,175,0.15);
}
[data-testid="stNumberInput"] input {
    color: var(--text);
    background: transparent;
}
[data-testid="stNumberInput"] button {
    background: #f8fafc;
    color: var(--muted);
}
[data-testid="stNumberInput"] button:hover {
    background: var(--accent-soft);
    color: var(--accent);
}

/* ---------- Select box ---------- */
[data-baseweb="select"] > div {
    background: var(--surface);
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    color: var(--text);
}
[data-baseweb="select"] > div:focus-within {
    border-color: var(--accent);
    box-shadow: 0 0 0 3px rgba(30,64,175,0.15);
}
[data-baseweb="select"] svg { fill: var(--muted); }

/* ---------- Button ---------- */
.stButton > button {
    width: 100%;
    height: 52px;
    border-radius: 8px;
    border: none;
    font-family: 'Inter', sans-serif;
    font-size: 1rem;
    font-weight: 600;
    color: #ffffff;
    background: var(--accent);
    transition: background 0.15s ease;
}
.stButton > button:hover {
    background: var(--accent-hover);
    color: #ffffff;
    border: none;
}
.stButton > button:focus-visible {
    outline: 3px solid rgba(30,64,175,0.35);
    outline-offset: 2px;
}

/* ---------- Result card ---------- */
.result-card {
    margin-top: 1.5rem;
    padding: 28px 32px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 6px solid var(--accent);
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 1rem;
}
.result-card.budget  { border-left-color: var(--green); }
.result-card.premium { border-left-color: var(--amber); }
.result-card.luxury  { border-left-color: var(--red); }

.result-card h2 {
    font-size: 0.95rem;
    font-weight: 500;
    color: var(--muted) !important;
    margin: 0 0 4px;
    padding: 0;
}
.result-card h1 {
    font-size: 2.8rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    color: var(--text);
    margin: 0;
    padding: 0;
    line-height: 1.1;
}
.result-card h3 {
    margin: 0;
    padding: 8px 18px;
    font-size: 0.95rem;
    font-weight: 600;
    color: var(--text) !important;
    background: #f1f5f9;
    border: 1px solid var(--border);
    border-radius: 999px;
}

/* ---------- Expander ---------- */
[data-testid="stExpander"] {
    background: var(--surface);
    border: 1px solid var(--border) !important;
    border-radius: 12px;
}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p {
    color: var(--text);
    font-weight: 600;
}
[data-testid="stExpander"] p,
[data-testid="stExpander"] li {
    color: #334155;
}
[data-testid="stExpander"] h3 {
    font-size: 1rem;
    margin-top: 0.8rem;
    color: var(--accent) !important;
}

/* ---------- Footer ---------- */
.footer {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 22px 20px;
    text-align: center;
}
.footer h2 {
    font-size: 1.1rem;
    font-weight: 600;
    color: var(--text) !important;
    margin: 0 0 4px;
    padding: 0;
}
.footer p {
    margin: 2px 0;
    color: var(--muted);
    font-size: 0.9rem;
}

@media (max-width: 700px) {
    .main-title { font-size: 1.6rem; }
    [data-testid="stImage"] img { height: 170px; }
    .result-card { padding: 22px 20px; }
    .result-card h1 { font-size: 2.2rem; }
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

with st.container(border=True):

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
        tier = "budget"
    elif price < 15000:
        category = "🟡 Premium Diamond"
        tier = "premium"
    else:
        category = "🔴 Luxury Diamond"
        tier = "luxury"

    st.markdown(
        f"""
        <div class="result-card {tier}">
            <div>
                <h2>💰 Estimated Diamond Price</h2>
                <h1>${price:,.2f}</h1>
            </div>
            <h3>{category}</h3>
        </div>
        """,
        unsafe_allow_html=True
    )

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
