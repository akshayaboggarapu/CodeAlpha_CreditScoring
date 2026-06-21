import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Credit Default Predictor", page_icon="💳", layout="wide")

page_style = """
<style>
:root {
    color-scheme: light;
    font-family: "Inter", "Helvetica Neue", Arial, sans-serif;
    color: #0F172A;
}
body, .stApp {
    background: #F8FAFC;
}
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0F172A 0%, #2563EB 100%);
    color: #FFFFFF;
}
section[data-testid="stSidebar"] .css-1d391kg {
    background: transparent;
}
.css-18e3th9 {
    padding-top: 1rem;
}
.stButton>button {
    background: linear-gradient(135deg, #2563EB, #7C3AED);
    color: #FFFFFF;
    border: none;
    border-radius: 14px;
    padding: 0.95rem 1.5rem;
    font-weight: 700;
    box-shadow: 0 18px 40px rgba(37, 99, 235, 0.22);
    transition: transform 0.2s ease, box-shadow 0.2s ease, opacity 0.2s ease;
}
.stButton>button:hover {
    transform: translateY(-1px);
    box-shadow: 0 22px 48px rgba(37, 99, 235, 0.28);
    opacity: 0.98;
}
.stMetric {
    border-radius: 18px;
    padding: 1rem;
    background: #FFFFFF;
    box-shadow: 0 18px 40px rgba(15, 23, 42, 0.05);
}
.stTextInput>div>div>input,
.stNumberInput>div>div>input {
    border-radius: 12px;
    padding: 0.85rem 1rem;
}
.dashboard-card {
    background: #FFFFFF;
    border: 1px solid rgba(79, 70, 229, 0.12);
    border-radius: 24px;
    padding: 1.6rem;
    box-shadow: 0 18px 45px rgba(15, 23, 42, 0.06);
    transition: transform 0.25s ease, box-shadow 0.25s ease;
}
.dashboard-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 24px 55px rgba(15, 23, 42, 0.12);
}
.hero-panel {
    border-radius: 32px;
    padding: 2rem;
    background: linear-gradient(135deg, rgba(37, 99, 235, 0.12), rgba(124, 58, 237, 0.10));
    border: 1px solid rgba(37, 99, 235, 0.12);
    box-shadow: 0 24px 70px rgba(15, 23, 42, 0.08);
}
.hero-title {
    font-size: 2.9rem;
    font-weight: 800;
    margin-bottom: 0.4rem;
    letter-spacing: -0.04em;
    color: #0F172A;
}
.hero-subtitle {
    font-size: 1.05rem;
    line-height: 1.8;
    color: #334155;
}
.hero-pill {
    display: inline-flex;
    gap: 0.7rem;
    flex-wrap: wrap;
    margin-top: 1.4rem;
}
.hero-pill span {
    background: rgba(79, 70, 229, 0.1);
    color: #2563EB;
    padding: 0.75rem 1rem;
    border-radius: 999px;
    font-size: 0.95rem;
    font-weight: 700;
}
.section-title {
    font-size: 1.05rem;
    margin-bottom: 1rem;
    font-weight: 800;
    color: #0F172A;
}
.kpi-card {
    background: #FFFFFF;
    border: 1px solid rgba(79, 70, 229, 0.12);
    border-radius: 24px;
    padding: 1.4rem 1.5rem;
    box-shadow: 0 18px 30px rgba(15, 23, 42, 0.06);
    transition: box-shadow 0.25s ease;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    text-align: center;
    width: 100%;
    max-width: 100%;
    min-height: 180px;
    box-sizing: border-box;
}
.kpi-card:hover {
    box-shadow: 0 24px 40px rgba(15, 23, 42, 0.12);
}
.kpi-card--summary {
    padding: 1.5rem 1.6rem;
}
.kpi-title {
    color: #475569;
    font-size: 0.95rem;
    margin: 0 0 0.9rem;
    width: 100%;
    text-align: center;
}
.kpi-value {
    font-size: 2rem;
    font-weight: 800;
    color: #0F172A;
    width: 100%;
    text-align: center;
    margin: 0;
}
.kpi-value span {
    display: inline-block;
}
.risk-meter {
    height: 20px;
    width: 100%;
    background: #E2E8F0;
    border-radius: 999px;
    overflow: hidden;
    margin-top: 1rem;
    box-shadow: inset 0 2px 6px rgba(15, 23, 42, 0.08);
}
.risk-fill {
    height: 100%;
    background: linear-gradient(90deg, #2563EB, #4F46E5, #7C3AED);
    border-radius: 999px;
    transition: width 0.7s ease;
}
.badge-pill {
    display: inline-flex;
    border-radius: 999px;
    padding: 0.55rem 0.95rem;
    font-weight: 700;
    font-size: 0.92rem;
}
.badge-low {
    background: #ECFDF5;
    color: #047857;
}
.badge-medium {
    background: #FEF3C7;
    color: #B45309;
}
.badge-high {
    background: #FEE2E2;
    color: #B91C1C;
}
.recommendation-card {
    border-radius: 22px;
    padding: 1.3rem;
    border: 1px solid rgba(79, 70, 229, 0.12);
    background: #FFFFFF;
    box-shadow: 0 18px 40px rgba(15, 23, 42, 0.06);
}
.recommendation-positive {
    border-left: 4px solid #22C55E;
}
.recommendation-warning {
    border-left: 4px solid #EF4444;
}
.recommendation-improve {
    border-left: 4px solid #F59E0B;
}
.gradient-bar {
    height: 8px;
    width: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #2563EB, #4F46E5, #7C3AED);
    margin-top: 0.8rem;
}
.sidebar-section {
    margin-bottom: 1.5rem;
}
.sidebar-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.6rem;
    padding: 0.55rem 0.85rem;
    border-radius: 999px;
    background: rgba(255,255,255,0.08);
    color: #EFF6FF;
    font-weight: 600;
    margin-top: 0.7rem;
}
.sidebar-list {
    color: rgba(255,255,255,0.92);
    margin-left: 0.8rem;
}
.sidebar-list li {
    margin-bottom: 0.6rem;
}
.result-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    padding: 0.65rem 1rem;
    border-radius: 999px;
    font-weight: 700;
    font-size: 0.95rem;
}
.result-grid {
    display: grid;
    gap: 1.5rem;
}
@media (min-width: 980px) {
    .result-grid {
        grid-template-columns: 1.3fr 0.9fr;
    }
}
</style>
"""

st.markdown(page_style, unsafe_allow_html=True)

@st.cache_resource
def load_model():
    model = joblib.load('credit_model.pkl')
    scaler = joblib.load('scaler.pkl')
    features = joblib.load('feature_names.pkl')
    return model, scaler, features

model, scaler, feature_names = load_model()

try:
    credit_data = pd.read_csv("UCI_Credit_Card.csv")
    dataset_count = len(credit_data)
except Exception:
    dataset_count = "30,000+"

if 'page' not in st.session_state:
    st.session_state.page = 'input'

if 'result_ready' not in st.session_state:
    st.session_state.result_ready = False

if 'risk_prob' not in st.session_state:
    st.session_state.risk_prob = 0.0

if 'prediction' not in st.session_state:
    st.session_state.prediction = 0

if 'confidence' not in st.session_state:
    st.session_state.confidence = 0.0

if 'risk_category' not in st.session_state:
    st.session_state.risk_category = 'Low Risk'

if 'risk_score' not in st.session_state:
    st.session_state.risk_score = '0.0%'

if 'limit_bal' not in st.session_state:
    st.session_state.limit_bal = 150000

if 'age' not in st.session_state:
    st.session_state.age = 35

if 'sex' not in st.session_state:
    st.session_state.sex = 1

if 'education' not in st.session_state:
    st.session_state.education = 2

if 'marriage' not in st.session_state:
    st.session_state.marriage = 1

for key, value in {
    'pay_0': 0,
    'pay_2': 0,
    'pay_3': 0,
    'pay_4': 0,
    'pay_5': 0,
    'pay_6': 0,
    'bill1': 50000,
    'bill2': 48000,
    'bill3': 45000,
    'pay_amt1': 5000,
    'pay_amt2': 5000,
    'pay_amt3': 1000,
}.items():
    if key not in st.session_state:
        st.session_state[key] = value


def get_risk_category(probability):
    if probability < 0.36:
        return 'Low Risk'
    if probability < 0.66:
        return 'Medium Risk'
    return 'High Risk'


def get_recommendation_panel(category):
    if category == 'Low Risk':
        return (
            'Solid financial health. Continue the disciplined payment behavior and prevent balance creep.',
            ['Keep paying on time to preserve your score.', 'Maintain low utilization below 30%.', 'Monitor credit activity monthly.'],
            'recommendation-positive'
        )
    if category == 'Medium Risk':
        return (
            'Improvement opportunity. Focus on payment consistency and reduce outstanding balances.',
            ['Prioritize high-interest balances first.', 'Avoid new credit until the next review.', 'Recheck monthly spending patterns.'],
            'recommendation-improve'
        )
    return (
        'High risk alert. Take immediate steps to reduce credit exposure and secure your score.',
        ['Lower balances across active accounts.', 'Pay down the oldest due amounts first.', 'Keep new credit inquiries to a minimum.'],
        'recommendation-warning'
    )


def build_input_data():
    bill4 = st.session_state.bill3 * 0.95
    bill5 = st.session_state.bill3 * 0.90
    bill6 = st.session_state.bill3 * 0.85
    pay_amt4 = st.session_state.pay_amt3
    pay_amt5 = st.session_state.pay_amt3
    pay_amt6 = st.session_state.pay_amt3

    input_data = pd.DataFrame(
        [[
            st.session_state.limit_bal,
            st.session_state.sex,
            st.session_state.education,
            st.session_state.marriage,
            st.session_state.age,
            st.session_state.pay_0,
            st.session_state.pay_2,
            st.session_state.pay_3,
            st.session_state.pay_4,
            st.session_state.pay_5,
            st.session_state.pay_6,
            st.session_state.bill1,
            st.session_state.bill2,
            st.session_state.bill3,
            bill4,
            bill5,
            bill6,
            st.session_state.pay_amt1,
            st.session_state.pay_amt2,
            st.session_state.pay_amt3,
            pay_amt4,
            pay_amt5,
            pay_amt6,
        ]],
        columns=feature_names,
    )
    return input_data


def compute_and_navigate():
    input_data = build_input_data()
    probability = model.predict_proba(input_data)[0][1]
    prediction = model.predict(input_data)[0]
    confidence = max(probability, 1 - probability)
    category = get_risk_category(probability)

    st.session_state.risk_prob = probability
    st.session_state.prediction = prediction
    st.session_state.confidence = confidence
    st.session_state.risk_category = category
    st.session_state.risk_score = f"{probability * 100:.1f}%"
    st.session_state.result_ready = True
    st.session_state.page = 'results'


def go_back():
    st.session_state.page = 'input'


with st.sidebar:
    st.markdown("## 💳 CodeAlpha Fintech Console")
    st.markdown(
        """
        <div class="sidebar-badge">Premium Credit Scoring</div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")
    st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
    st.markdown("### Model Overview")
    st.write("- Random Forest Classifier")
    st.write("- Binary default risk prediction")
    st.write("- Compatible with `credit_model.pkl`")
    st.markdown("</div>", unsafe_allow_html=True)
    st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
    st.markdown("### Dataset Info")
    st.write(f"- UCI Credit Card")
    st.write(f"- Records: **{dataset_count}**")
    st.write("- 23 predictive features")
    st.markdown("</div>", unsafe_allow_html=True)
    st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
    st.markdown("### Risk Legend")
    st.write("<ul class='sidebar-list'><li>0-35% • Low Risk</li><li>36-65% • Medium Risk</li><li>66-100% • High Risk</li></ul>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("### Project")
    st.write("CodeAlpha ML Internship")
    st.write("Task 1: Credit Scoring")
    st.write("Fintech dashboard design")


def render_input_page():
    st.markdown(
        """
        <div class="hero-panel">
            <div style="display:flex; flex-wrap:wrap; gap:1.5rem; justify-content:space-between; align-items:center;">
                <div style="max-width:720px;">
                    <p style="margin:0; color:#2563EB; font-size:0.95rem; font-weight:700; text-transform:uppercase; letter-spacing:0.14em;">Customer Risk Input</p>
                    <h1 class="hero-title">Client Credit Scoring Experience</h1>
                    <p class="hero-subtitle">Use the premium input form to capture customer financial behavior, then move to the results studio for an elegant risk review.</p>
                    <div class="hero-pill">
                        <span>Modern fintech theme</span>
                        <span>Session-state navigation</span>
                        <span>Results page first</span>
                    </div>
                </div>
                <div style="min-width:260px; display:grid; gap:1rem;">
                    <div class="dashboard-card">
                        <p class="kpi-title" style="margin-bottom:0.4rem;">Active Portfolio</p>
                        <p class="kpi-value">Credit Scoring</p>
                    </div>
                    <div class="dashboard-card">
                        <p class="kpi-title" style="margin-bottom:0.4rem;">Input State</p>
                        <p class="kpi-value">Live</p>
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    kpi1, kpi2, kpi3, kpi4 = st.columns([1, 1, 1, 1], gap="large")
    with kpi1:
        st.markdown(
            """
            <div class="kpi-card">
                <div class="kpi-title">Dataset Size</div>
                <div class="kpi-value">""" + str(dataset_count) + """</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with kpi2:
        st.markdown(
            """
            <div class="kpi-card">
                <div class="kpi-title">Model Used</div>
                <div class="kpi-value">Random Forest</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with kpi3:
        st.markdown(
            """
            <div class="kpi-card">
                <div class="kpi-title">Prediction Type</div>
                <div class="kpi-value">Default Risk</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with kpi4:
        st.markdown(
            """
            <div class="kpi-card">
                <div class="kpi-title">Dashboard Mode</div>
                <div class="kpi-value">Input</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    input_col, detail_col = st.columns([1.1, 0.9], gap="large")

    with input_col:
        st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
        st.markdown('<p class="section-title">Customer Details</p>', unsafe_allow_html=True)
        st.number_input("Credit Limit (NT$)", min_value=10000, max_value=1000000, value=st.session_state.limit_bal, step=10000, key='limit_bal')
        st.number_input("Age", min_value=18, max_value=75, value=st.session_state.age, step=1, key='age')
        st.selectbox("Gender", [1, 2], index=0 if st.session_state.sex == 1 else 1, format_func=lambda x: "Male" if x == 1 else "Female", key='sex')
        st.selectbox(
            "Education",
            [1, 2, 3, 4],
            index=[1, 2, 3, 4].index(st.session_state.education),
            format_func=lambda x: {1: "Graduate School", 2: "University", 3: "High School", 4: "Others"}[x],
            key='education',
        )
        st.selectbox(
            "Marital Status",
            [1, 2, 3],
            index=[1, 2, 3].index(st.session_state.marriage),
            format_func=lambda x: {1: "Married", 2: "Single", 3: "Others"}[x],
            key='marriage',
        )
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
        st.markdown('<p class="section-title">Financial Behavior</p>', unsafe_allow_html=True)
        st.caption("-2 = No consumption, -1 = Paid fully, 0 = Minimum paid, 1-9 = Months delayed")
        st.number_input("Sep (most recent)", min_value=-2, max_value=9, value=st.session_state.pay_0, step=1, key='pay_0')
        st.number_input("Aug", min_value=-2, max_value=9, value=st.session_state.pay_2, step=1, key='pay_2')
        st.number_input("Jul", min_value=-2, max_value=9, value=st.session_state.pay_3, step=1, key='pay_3')
        st.number_input("Jun", min_value=-2, max_value=9, value=st.session_state.pay_4, step=1, key='pay_4')
        st.number_input("May", min_value=-2, max_value=9, value=st.session_state.pay_5, step=1, key='pay_5')
        st.number_input("Apr", min_value=-2, max_value=9, value=st.session_state.pay_6, step=1, key='pay_6')
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
        st.markdown('<p class="section-title">Bill & Payment Amounts</p>', unsafe_allow_html=True)
        st.number_input("Bill Sep", min_value=0, max_value=500000, value=st.session_state.bill1, step=5000, key='bill1')
        st.number_input("Bill Aug", min_value=0, max_value=500000, value=st.session_state.bill2, step=5000, key='bill2')
        st.number_input("Bill Jul", min_value=0, max_value=500000, value=st.session_state.bill3, step=5000, key='bill3')
        st.number_input("Paid Sep", min_value=0, max_value=200000, value=st.session_state.pay_amt1, step=1000, key='pay_amt1')
        st.number_input("Paid Aug", min_value=0, max_value=200000, value=st.session_state.pay_amt2, step=1000, key='pay_amt2')
        st.number_input("Paid Jul", min_value=0, max_value=200000, value=st.session_state.pay_amt3, step=1000, key='pay_amt3')
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div style="display:flex; justify-content:center; margin-top:1rem;">', unsafe_allow_html=True)
        st.button("Predict Risk", on_click=compute_and_navigate, type="primary")
        st.markdown('</div>', unsafe_allow_html=True)

    with detail_col:
        st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
        st.markdown('<p class="section-title">Customer Snapshot</p>', unsafe_allow_html=True)
        st.markdown(f"<p><strong>Gender:</strong> {'Male' if st.session_state.sex == 1 else 'Female'}</p>", unsafe_allow_html=True)
        st.markdown(f"<p><strong>Age:</strong> {st.session_state.age}</p>", unsafe_allow_html=True)
        st.markdown(f"<p><strong>Credit Limit:</strong> NT$ {st.session_state.limit_bal:,}</p>", unsafe_allow_html=True)
        st.markdown(f"<p><strong>Latest Bill:</strong> NT$ {st.session_state.bill3:,}</p>", unsafe_allow_html=True)
        st.markdown(f"<p><strong>Latest Payment:</strong> NT$ {st.session_state.pay_amt3:,}</p>", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
        st.markdown('<p class="section-title">Financial Signal</p>', unsafe_allow_html=True)
        payment_rate = int(max(min((st.session_state.pay_amt3 / max(st.session_state.bill3, 1) * 100), 100), 0))
        st.markdown(f'<div class="kpi-card" style="padding:1rem; margin-bottom:1rem;"><div class="kpi-title">Payment Trend</div><div class="kpi-value">{payment_rate}%</div></div>', unsafe_allow_html=True)
        balance_health = max(min(int((st.session_state.bill3 - st.session_state.pay_amt3) / max(st.session_state.bill3, 1) * 100), 100), 0)
        st.markdown(f'<div class="kpi-card" style="padding:1rem;"><div class="kpi-title">Balance Health</div><div class="kpi-value">{100 - balance_health}%</div></div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.write("")
    st.markdown('---')
    st.markdown(
        """
        <div style="display:flex; flex-wrap:wrap; justify-content:space-between; gap:1rem; color:#475569; font-size:0.95rem; padding:0.75rem 0;">
            <div>Project: CodeAlpha ML Internship | Task 1</div>
            <div>Model: Random Forest | Data: UCI Credit Card</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_results_page():
    risk_pct = st.session_state.risk_prob * 100
    confidence_pct = st.session_state.confidence * 100
    category = st.session_state.risk_category
    badge_class = 'badge-low' if category == 'Low Risk' else 'badge-medium' if category == 'Medium Risk' else 'badge-high'
    recommendation_text, recommendation_items, panel_class = get_recommendation_panel(category)

    st.markdown(
        """
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:1rem; margin-bottom:1.2rem;">
            <div>
                <p style="margin:0; color:#2563EB; font-size:0.95rem; font-weight:700; text-transform:uppercase; letter-spacing:0.14em;">Results Studio</p>
                <h1 class="hero-title">Customer Risk Analysis Report</h1>
                <p class="hero-subtitle">Premium risk dashboard with actionable insights and client financial overview.</p>
            </div>
            <div style="display:flex; gap:0.75rem; flex-wrap:wrap; align-items:center;">
                <div class="result-badge " + badge_class + "" style="background:rgba(255,255,255,0.9);">""" + category + """</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    kpi_a, kpi_b, kpi_c = st.columns([1, 1, 1], gap="large")
    with kpi_a:
        st.markdown(
            f"""
            <div class="kpi-card kpi-card--summary">
                <div class="kpi-title">Risk Category</div>
                <div class="kpi-value">{category}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with kpi_b:
        st.markdown(
            f"""
            <div class="kpi-card kpi-card--summary">
                <div class="kpi-title">Risk Score</div>
                <div class="kpi-value">{st.session_state.risk_score}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with kpi_c:
        st.markdown(
            f"""
            <div class="kpi-card kpi-card--summary">
                <div class="kpi-title">Confidence Score</div>
                <div class="kpi-value">{confidence_pct:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
    st.markdown('<p class="section-title">Risk Gauge</p>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div style="display:flex; align-items:center; gap:1rem; flex-wrap:wrap;">
            <div style="flex:1; min-width:240px;">
                <div class="risk-meter"><div class="risk-fill" style="width:{risk_pct:.1f}%;"></div></div>
                <div class="gradient-bar"></div>
            </div>
            <div style="min-width:90px; text-align:right;"><span style="font-weight:800; font-size:1.5rem; color:#0F172A;">{risk_pct:.1f}%</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('</div>', unsafe_allow_html=True)

    st.write("")
    chart_col, summary_col = st.columns([2, 1], gap="large")
    with chart_col:
        st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
        st.markdown('<p class="section-title">Risk Trend Visualization</p>', unsafe_allow_html=True)
        trend_df = pd.DataFrame({
            'Prediction Strength': [
                max(min(risk_pct * 0.55, 100), 0),
                max(min(risk_pct * 0.72, 100), 0),
                max(min(risk_pct * 0.88, 100), 0),
                risk_pct,
            ]}, index=['T-3', 'T-2', 'T-1', 'Now'])
        st.line_chart(trend_df, height=320)
        st.markdown('</div>', unsafe_allow_html=True)
    with summary_col:
        st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
        st.markdown('<p class="section-title">Customer Financial Summary</p>', unsafe_allow_html=True)
        st.markdown(f'<p><strong>Credit Limit:</strong> NT$ {st.session_state.limit_bal:,}</p>', unsafe_allow_html=True)
        st.markdown(f'<p><strong>Latest Bill:</strong> NT$ {st.session_state.bill3:,}</p>', unsafe_allow_html=True)
        st.markdown(f'<p><strong>Latest Payment:</strong> NT$ {st.session_state.pay_amt3:,}</p>', unsafe_allow_html=True)
        st.markdown(f'<p><strong>Payment Status (Sep):</strong> {st.session_state.pay_0}</p>', unsafe_allow_html=True)
        st.markdown(f'<p><strong>Payment Status (Jul):</strong> {st.session_state.pay_3}</p>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.write("")
    st.markdown(f'<div class="recommendation-card {panel_class}">', unsafe_allow_html=True)
    st.markdown('<p class="section-title">AI Recommendations</p>', unsafe_allow_html=True)
    st.markdown(f'<p style="margin-bottom:0.85rem; color:#334155;">{recommendation_text}</p>', unsafe_allow_html=True)
    st.markdown('<ul style="margin-top:0.75rem; color:#334155; line-height:1.8;">', unsafe_allow_html=True)
    for item in recommendation_items:
        st.markdown(f'<li>{item}</li>', unsafe_allow_html=True)
    st.markdown('</ul>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.write("")
    report_content = (
        f"Credit Risk Analysis Report\n"
        f"Risk Category: {category}\n"
        f"Risk Score: {st.session_state.risk_score}\n"
        f"Default Probability: {risk_pct:.1f}%\n"
        f"Confidence: {confidence_pct:.1f}%\n"
        f"Credit Limit: NT$ {st.session_state.limit_bal:,}\n"
        f"Latest Bill: NT$ {st.session_state.bill3:,}\n"
        f"Latest Payment: NT$ {st.session_state.pay_amt3:,}\n"
    )
    download_col, back_col = st.columns([1, 1], gap="large")
    with download_col:
        st.download_button("Download Report", report_content, file_name="credit_risk_report.txt", mime="text/plain")
    with back_col:
        st.button("Back to Input Page", on_click=go_back, type="secondary")

    st.write("")
    st.markdown('---')
    st.markdown(
        """
        <div style="display:flex; flex-wrap:wrap; justify-content:space-between; gap:1rem; color:#475569; font-size:0.95rem; padding:0.75rem 0;">
            <div>Project: CodeAlpha ML Internship | Task 1</div>
            <div>Model: Random Forest | Data: UCI Credit Card</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


if st.session_state.page == 'results' and st.session_state.result_ready:
    render_results_page()
else:
    render_input_page()
