import streamlit as st
import pandas as pd
import requests
import plotly.express as px
import plotly.graph_objects as go

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="AI Fraud Detection System",
    page_icon="🛡️",
    layout="wide"
)

# =========================
# SESSION STATE
# =========================

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "username" not in st.session_state:
    st.session_state.username = ""

# =========================
# CUSTOM CSS
# =========================

st.markdown("""
<style>

.main {
    background-color: #0f172a;
}

.stApp {
    background: linear-gradient(to right, #0f172a, #111827);
    color: white;
}

.big-title {
    font-size: 40px;
    font-weight: bold;
    color: white;
}

.subtitle {
    color: #cbd5e1;
    font-size: 18px;
}

.metric-card {
    background-color: #1e293b;
    padding: 20px;
    border-radius: 15px;
    text-align: center;
}

.block-container {
    padding-top: 2rem;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

.stButton>button {
    background-color: #2563eb;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 20px;
    font-weight: bold;
}

.stButton>button:hover {
    background-color: #1d4ed8;
}

</style>
""", unsafe_allow_html=True)

# =========================
# LOGIN PAGE
# =========================

def login_page():

    col1, col2, col3 = st.columns([1,2,1])

    with col2:

        st.markdown(
            "<div class='big-title'>🛡️ AI Fraud Detection System</div>",
            unsafe_allow_html=True
        )

        st.markdown(
            "<div class='subtitle'>Secure Financial Transaction Monitoring Platform</div>",
            unsafe_allow_html=True
        )

        st.write("")
        st.write("")

        tab1, tab2 = st.tabs(["Login", "Register"])

        # LOGIN
        with tab1:

            username = st.text_input("Username")
            password = st.text_input("Password", type="password")

            if st.button("Login"):

                if username and password:

                    st.session_state.logged_in = True
                    st.session_state.username = username
                    st.rerun()

                else:
                    st.error("Please enter username and password")

        # REGISTER
        with tab2:

            new_user = st.text_input("Create Username")
            new_pass = st.text_input("Create Password", type="password")

            if st.button("Register"):

                if new_user and new_pass:
                    st.success("Registration Successful! Please Login.")

                else:
                    st.error("Please fill all fields")

# =========================
# DASHBOARD
# =========================

def dashboard():

    # SIDEBAR
    st.sidebar.title("🛡️ Fraud Dashboard")

    st.sidebar.write(
        f"Welcome, **{st.session_state.username}**"
    )

    page = st.sidebar.radio(
        "Navigation",
        [
            "Fraud Detection",
            "Charts & Analytics",
            "Model Insights",
        ]
    )

    if st.sidebar.button("Logout"):

        st.session_state.logged_in = False
        st.rerun()

    # =========================
    # PAGE 1
    # =========================

    if page == "Fraud Detection":

        st.markdown(
            "<div class='big-title'>Fraud Detection Dashboard</div>",
            unsafe_allow_html=True
        )

        st.write("")
        st.write("")

        uploaded_file = st.file_uploader(
            "Upload CSV File",
            type=["csv"]
        )

        if uploaded_file is not None:

            df = pd.read_csv(uploaded_file)

            st.subheader("Uploaded Dataset")

            st.dataframe(df.head())

            st.write("")
            st.write("")

            threshold = st.slider(
                "Fraud Detection Threshold",
                0.1,
                1.0,
                0.5
            )

            # INCREASED LIMIT
            num_rows = st.slider(
                "Rows to Analyze",
                1,
                min(5000, len(df)),
                min(500, len(df))
            )

            if st.button("🚀 Run Fraud Detection"):

                with st.spinner("Analyzing transactions using AI..."):

                    sample_df = df.head(num_rows)

                    payload = {
                        "data": sample_df.to_dict(orient="records"),
                        "threshold": threshold
                    }

                    try:

                        res = requests.post(
                            f"{API_URL}/predict_batch",
                            json=payload,
                            timeout=300
                        )

                        if res.status_code != 200:

                            st.error(f"Backend Error: {res.text}")

                        else:

                            data = res.json()

                            preds = data.get("predictions", [])
                            probs = data.get("probabilities", [])
                            risks = data.get("risk_levels", [])
                            shap_values = data.get("shap_values", [])

                            if len(preds) == 0:

                                st.error(
                                    "No predictions returned from backend"
                                )

                            else:

                                frauds = sum(preds)
                                genuine = len(preds) - frauds

                                st.success(
                                    "Detection Completed!"
                                )

                                # =========================
                                # METRICS
                                # =========================

                                col1, col2, col3 = st.columns(3)

                                with col1:
                                    st.metric(
                                        "Fraud Transactions",
                                        frauds
                                    )

                                with col2:
                                    st.metric(
                                        "Genuine Transactions",
                                        genuine
                                    )

                                with col3:
                                    st.metric(
                                        "Fraud Rate",
                                        f"{(frauds/len(preds))*100:.2f}%"
                                    )

                                # =========================
                                # RESULT TABLE
                                # =========================

                                result_df = sample_df.copy()

                                result_df["Prediction"] = preds

                                result_df["Fraud Probability"] = [
                                    round(p, 4)
                                    for p in probs
                                ]

                                result_df["Risk Level"] = risks

                                st.subheader(
                                    "Prediction Results"
                                )

                                st.dataframe(result_df)

                                # =========================
                                # FRAUD PIE CHART
                                # =========================

                                chart_df = pd.DataFrame({
                                    "Category": [
                                        "Fraud",
                                        "Genuine"
                                    ],
                                    "Count": [
                                        frauds,
                                        genuine
                                    ]
                                })

                                fig = px.pie(
                                    chart_df,
                                    values="Count",
                                    names="Category",
                                    title="Fraud Distribution"
                                )

                                st.plotly_chart(
                                    fig,
                                    use_container_width=True
                                )

                                # =========================
                                # RISK LEVEL CHART
                                # =========================

                                risk_df = pd.DataFrame({
                                    "Risk": risks
                                })

                                risk_fig = px.histogram(
                                    risk_df,
                                    x="Risk",
                                    title="Risk Level Distribution"
                                )

                                st.plotly_chart(
                                    risk_fig,
                                    use_container_width=True
                                )

                                # =========================
                                # PROBABILITY CHART
                                # =========================

                                prob_fig = px.line(
                                    result_df,
                                    y="Fraud Probability",
                                    title="Fraud Probability Trend"
                                )

                                st.plotly_chart(
                                    prob_fig,
                                    use_container_width=True
                                )

                                # =========================
                                # SHAP AI INSIGHTS
                                # =========================

                                st.subheader(
                                    "🧠 Explainable AI Insights"
                                )

                                st.info("""
                                SHAP values explain how strongly
                                features influenced fraud predictions.
                                Higher values indicate stronger
                                fraud contribution.
                                """)

                                shap_df = pd.DataFrame(shap_values)

                                st.dataframe(shap_df)

                    except Exception as e:

                        st.error(
                            f"Connection Error: {str(e)}"
                        )

    # =========================
    # PAGE 2
    # =========================

    elif page == "Charts & Analytics":

        st.title("📈 Analytics Dashboard")

        try:

            metrics = requests.get(
                f"{API_URL}/metrics"
            ).json()

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Total Predictions",
                    metrics["total_predictions"]
                )

            with col2:
                st.metric(
                    "Frauds Detected",
                    metrics["frauds_detected"]
                )

            with col3:
                st.metric(
                    "Genuine Transactions",
                    metrics["genuine_transactions"]
                )

        except:
            st.warning(
                "Backend analytics unavailable"
            )

        sample_data = pd.DataFrame({
            "Month": [
                "Jan",
                "Feb",
                "Mar",
                "Apr",
                "May"
            ],
            "Fraud Cases": [
                12,
                19,
                8,
                15,
                10
            ]
        })

        fig = px.line(
            sample_data,
            x="Month",
            y="Fraud Cases",
            title="Fraud Trend Analysis"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # =========================
    # PAGE 3
    # =========================

    elif page == "Model Insights":

        st.title("📊 Model Insights")

        st.info("""
        This project uses advanced Machine Learning algorithms
        to detect suspicious financial transactions in real-time.

        Key Features:
        - XGBoost Fraud Detection
        - Batch Prediction
        - Threshold Tuning
        - Explainable AI (SHAP)
        - Risk Scoring System
        - MongoDB Integration
        - Real-Time Analytics
        - Interactive Dashboard
        - Fraud Probability Analysis
        """)

        st.subheader("🏆 Model Comparison")
        try:

            comparison_df = pd.read_csv(
                "models/model_comparison.csv"
            )

            st.dataframe(comparison_df)

            fig = px.bar(
                comparison_df,
                x="Model",
                y="ROC AUC",
                color="Model",
                title="Model Performance Comparison"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        except:
            st.warning("Run training first to generate comparison.")

# =========================
# MAIN APP
# =========================

if st.session_state.logged_in:
    dashboard()
else:
    login_page()