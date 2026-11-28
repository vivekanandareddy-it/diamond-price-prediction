import streamlit as st
import pandas as pd
import joblib

# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="Diamond Price Predictor",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =========================
# LOAD MODEL FILES
# =========================


@st.cache_resource
def load_artifacts():
    return (
        joblib.load("knn_model.pkl"),
        joblib.load("scaler.pkl"),
        joblib.load("ordinal_encoder.pkl"),
    )


try:
    model, scaler, oe = load_artifacts()
except FileNotFoundError as e:
    st.error(
        f"Model file not found: {e.filename}. Place knn_model.pkl, scaler.pkl and "
        "ordinal_encoder.pkl in the same folder as this app and restart."
    )
    st.stop()

# =========================
# STYLE
# Look: a gemologist's grading report. Pale cool paper, deep ink text,
# one facet-blue accent, serif headline, clean sans for the controls.
# =========================

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@500;600;700&family=Figtree:wght@400;500;600;700&display=swap');

:root {
    --paper: #F4F7FB;
    --card: #FFFFFF;
    --ink: #14213D;
    --muted: #5B6B85;
    --line: #D9E1EC;
    --facet: #2563EB;
    --facet-soft: #E3ECFD;
    --budget: #1F9D6B;
    --premium: #D99A1E;
    --luxury: #C2410C;
}

html, body, .stApp, [data-testid="stAppViewContainer"] {
    background: var(--paper) !important;
    font-family: 'Figtree', sans-serif;
    color: var(--ink);
}

[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }

.block-container {
    max-width: 1180px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}

/* ---------- Masthead ---------- */
.masthead {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 2rem;
    padding-bottom: 1.5rem;
    border-bottom: 2px solid var(--ink);
    margin-bottom: 1.75rem;
}
.masthead h1 {
    font-family: 'Cormorant Garamond', serif;
    font-weight: 700;
    font-size: clamp(2.4rem, 5vw, 4rem);
    line-height: 1.02;
    letter-spacing: -0.01em;
    color: var(--ink);
    margin: 0;
    padding: 0;
}
.masthead p {
    margin: 0.6rem 0 0;
    color: var(--muted);
    font-size: 1.05rem;
    max-width: 34rem;
}
.facts {
    display: flex;
    gap: 2rem;
    text-align: right;
    white-space: nowrap;
}
.facts div b {
    display: block;
    font-family: 'Cormorant Garamond', serif;
    font-size: 1.9rem;
    line-height: 1;
    color: var(--ink);
}
.facts div span { font-size: 0.85rem; color: var(--muted); }

/* ---------- Panels ---------- */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--card);
    border: 1px solid var(--line) !important;
    border-radius: 6px !important;
    box-shadow: none !important;
}
.panel-title {
    font-family: 'Cormorant Garamond', serif;
    font-size: 1.6rem;
    font-weight: 700;
    color: var(--ink);
    margin: 0 0 0.15rem;
}
.panel-note { color: var(--muted); font-size: 0.92rem; margin-bottom: 0.75rem; }

/* ---------- Widgets ---------- */
.stApp label, .stApp [data-testid="stWidgetLabel"] p {
    color: var(--ink) !important;
    font-weight: 600;
    font-size: 0.95rem;
}
[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
    background: var(--facet) !important;
    box-shadow: 0 0 0 4px var(--facet-soft);
}
[data-testid="stSliderThumbValue"], [data-testid="stSlider"] [data-testid="stTickBarMin"],
[data-testid="stSlider"] [data-testid="stTickBarMax"] { color: var(--ink) !important; }

.stButton > button {
    width: 100%;
    height: 3.4rem;
    border-radius: 4px;
    border: none;
    font-family: 'Figtree', sans-serif;
    font-size: 1.05rem;
    font-weight: 700;
    color: #fff;
    background: var(--ink);
    transition: background 0.15s ease;
}
.stButton > button:hover { background: var(--facet); color: #fff; border: none; }
.stButton > button:focus-visible { outline: 3px solid var(--facet-soft); outline-offset: 2px; }

/* ---------- Appraisal panel ---------- */
.appraisal { text-align: center; padding: 0.5rem 0.5rem 0.25rem; }
.appraisal svg { width: 150px; height: auto; margin-bottom: 0.5rem; }
.appraisal .label { color: var(--muted); font-size: 0.95rem; }
.appraisal .price {
    font-family: 'Cormorant Garamond', serif;
    font-weight: 700;
    font-size: clamp(3rem, 6vw, 4.6rem);
    line-height: 1.05;
    color: var(--ink);
    margin: 0.2rem 0 0.6rem;
}
.tier {
    display: inline-block;
    padding: 0.3rem 0.9rem;
    border-radius: 999px;
    font-weight: 700;
    font-size: 0.95rem;
    color: #fff;
}
.tier.budget { background: var(--budget); }
.tier.premium { background: var(--premium); }
.tier.luxury { background: var(--luxury); }

.meter { margin: 1.6rem 0.25rem 0.4rem; text-align: left; }
.meter .bar {
    position: relative;
    height: 10px;
    border-radius: 5px;
    background: linear-gradient(90deg,
        var(--budget) 0 25%, var(--premium) 25% 75%, var(--luxury) 75% 100%);
}
.meter .pin {
    position: absolute;
    top: -6px;
    width: 4px;
    height: 22px;
    background: var(--ink);
    border-radius: 2px;
    transform: translateX(-2px);
}
.meter .ticks {
    display: flex;
    justify-content: space-between;
    margin-top: 0.45rem;
    font-size: 0.8rem;
    color: var(--muted);
}

.summary {
    margin-top: 1.4rem;
    border-top: 1px solid var(--line);
    padding-top: 0.9rem;
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.5rem 1rem;
    text-align: left;
    font-size: 0.92rem;
}
.summary span { color: var(--muted); }
.summary b { float: right; color: var(--ink); }

.empty { text-align: center; padding: 2.5rem 1rem; color: var(--muted); }
.empty svg { width: 110px; opacity: 0.35; margin-bottom: 0.75rem; }
.empty b { display: block; color: var(--ink); font-size: 1.05rem; margin-bottom: 0.25rem; }

/* ---------- Footer ---------- */
.colophon {
    margin-top: 2.5rem;
    padding-top: 1rem;
    border-top: 1px solid var(--line);
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
    color: var(--muted);
    font-size: 0.9rem;
}

@media (max-width: 800px) {
    .masthead { flex-direction: column; align-items: flex-start; }
    .facts { text-align: left; }
}
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)

DIAMOND_SVG = """
<svg viewBox="0 0 120 100" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <polygon points="30,8 90,8 116,38 60,94 4,38" fill="#E3ECFD" stroke="#14213D" stroke-width="2.5" stroke-linejoin="round"/>
  <polygon points="4,38 116,38 60,94" fill="#B9CFFA"/>
  <polygon points="30,8 44,38 60,8" fill="#F4F7FB"/>
  <polygon points="60,8 76,38 90,8" fill="#CFE0FC"/>
  <polyline points="4,38 116,38" fill="none" stroke="#14213D" stroke-width="2.5"/>
  <polyline points="30,8 44,38 60,94 76,38 90,8" fill="none" stroke="#14213D" stroke-width="2" stroke-linejoin="round"/>
  <polyline points="44,38 60,8 76,38" fill="none" stroke="#14213D" stroke-width="2" stroke-linejoin="round"/>
</svg>
"""

# =========================
# MASTHEAD
# =========================

st.markdown(
    f"""
    <div class="masthead">
        <div>
            <h1>Diamond price estimator</h1>
            <p>Enter a stone's measurements and clarity grade to get an estimated
            retail price from a model trained on real sales data.</p>
        </div>
        <div class="facts">
            <div><b>54,000+</b><span>diamonds in training data</span></div>
            <div><b>KNN</b><span>regression model</span></div>
            <div><b>5</b><span>inputs</span></div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# =========================
# LAYOUT: inputs left, appraisal right
# =========================

left, right = st.columns([1.15, 1], gap="large")

CLARITY_ORDER = ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]
CLARITY_HELP = {
    "I1": "Inclusions visible to the eye",
    "SI2": "Slightly included, often visible",
    "SI1": "Slightly included, hard to see",
    "VS2": "Very slightly included",
    "VS1": "Very slightly included, minor",
    "VVS2": "Very, very slightly included",
    "VVS1": "Inclusions barely detectable",
    "IF": "Internally flawless",
}

with left:
    with st.container(border=True):
        st.markdown("<div class='panel-title'>Stone details</div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='panel-note'>Use the values from the grading report or the stone itself.</div>",
            unsafe_allow_html=True,
        )

        carat = st.slider("Carat weight", 0.2, 5.0, 0.5, 0.01)

        a, b = st.columns(2)
        with a:
            depth = st.slider("Depth (%)", 43.0, 79.0, 61.5, 0.1)
        with b:
            table = st.slider("Table (%)", 43.0, 95.0, 57.0, 0.1)

        y = st.slider("Width, Y (mm)", 3.0, 11.0, 4.25, 0.01)

        clarity = st.select_slider("Clarity grade", options=CLARITY_ORDER, value="SI1")
        st.caption(f"{clarity}: {CLARITY_HELP[clarity]}")

        st.write("")
        predict = st.button("Estimate price")

# =========================
# PREDICTION (logic unchanged)
# =========================

if predict:
    input_data = pd.DataFrame({
        "carat": [carat],
        "depth": [depth],
        "table": [table],
        "y": [y],
    })

    input_scaled = scaler.transform(input_data)
    input_encoded = oe.transform([[clarity]])

    input_variable = pd.DataFrame({
        "carat": [input_scaled[0, 0]],
        "clarity": [input_encoded[0, 0]],
        "depth": [input_scaled[0, 1]],
        "table": [input_scaled[0, 2]],
        "y": [input_scaled[0, 3]],
    })

    price = float(model.predict(input_variable)[0])

    st.session_state["result"] = {
        "price": price,
        "carat": carat,
        "clarity": clarity,
        "depth": depth,
        "table": table,
        "y": y,
    }

# =========================
# APPRAISAL PANEL
# =========================

with right:
    with st.container(border=True):
        st.markdown("<div class='panel-title'>Appraisal</div>", unsafe_allow_html=True)

        res = st.session_state.get("result")

        if res is None:
            st.markdown(
                f"""
                <div class="empty">
                    {DIAMOND_SVG}
                    <b>No estimate yet</b>
                    Set the stone details, then select Estimate price.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            price = res["price"]

            if price < 5000:
                tier_class, tier_name = "budget", "Budget"
            elif price < 15000:
                tier_class, tier_name = "premium", "Premium"
            else:
                tier_class, tier_name = "luxury", "Luxury"

            pin = min(max(price / 20000, 0), 1) * 100

            st.markdown(
                f"""
                <div class="appraisal">
                    {DIAMOND_SVG}
                    <div class="label">Estimated price</div>
                    <div class="price">${price:,.0f}</div>
                    <span class="tier {tier_class}">{tier_name}</span>

                    <div class="meter">
                        <div class="bar"><div class="pin" style="left:{pin:.1f}%"></div></div>
                        <div class="ticks"><span>$0</span><span>$5,000</span><span>$15,000</span><span>$20,000+</span></div>
                    </div>

                    <div class="summary">
                        <div><span>Carat</span><b>{res['carat']:.2f}</b></div>
                        <div><span>Clarity</span><b>{res['clarity']}</b></div>
                        <div><span>Depth</span><b>{res['depth']:.1f}%</b></div>
                        <div><span>Table</span><b>{res['table']:.1f}%</b></div>
                        <div><span>Width (Y)</span><b>{res['y']:.2f} mm</b></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

# =========================
# ABOUT
# =========================

st.write("")
with st.expander("About this model"):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Inputs**\n\n- Carat\n- Clarity\n- Depth\n- Table\n- Width (Y)")
    with c2:
        st.markdown(
            "**Method**\n\n- KNN regression\n- Ordinal encoding for clarity\n- Standard scaling for measurements"
        )
    with c3:
        st.markdown("**Built with**\n\n- Python\n- Streamlit\n- Pandas\n- Scikit-learn\n- Joblib")

# =========================
# FOOTER
# =========================

st.markdown(
    """
    <div class="colophon">
        <span>Estimates are model predictions, not formal appraisals.</span>
        <span>Developed by Vivekananda Reddy</span>
    </div>
    """,
    unsafe_allow_html=True,
)
