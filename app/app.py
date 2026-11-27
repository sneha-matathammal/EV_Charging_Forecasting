
"""
EV Charging Energy Forecasting Dashboard

Interactive dashboard for predicting EV charging energy
using historical user behavior and a trained Random Forest model.
"""

import sys
from pathlib import Path
from datetime import datetime

import streamlit as st
import pandas as pd


# ==========================================================
# PATHS AND IMPORTS
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_loader import load_data
from prediction_service import generate_prediction


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="EV Energy Forecast",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================================
# CUSTOM CSS
# ==========================================================

st.markdown(
    """
    <style>

    .stApp {
        background-color: #0b1220;
        color: #e5e7eb;
    }

    [data-testid="stSidebar"] {
        background-color: #111c2e;
    }

    .main-title {
        font-size: 34px;
        font-weight: 750;
        color: #f8fafc;
        margin-bottom: 5px;
    }

    .subtitle {
        color: #94a3b8;
        font-size: 15px;
        margin-bottom: 25px;
    }

    .section-title {
        font-size: 21px;
        font-weight: 650;
        color: #f1f5f9;
        margin-top: 15px;
    }

    .prediction-card {
        background: linear-gradient(
            135deg,
            #123b35,
            #14532d
        );
        padding: 25px;
        border-radius: 14px;
        border: 1px solid #26745a;
        margin-top: 15px;
        margin-bottom: 20px;
    }

    .prediction-label {
        color: #bbf7d0;
        font-size: 14px;
    }

    .prediction-value {
        color: white;
        font-size: 42px;
        font-weight: 750;
    }

    div[data-testid="stMetric"] {
        background-color: #142033;
        border: 1px solid #26364d;
        padding: 16px;
        border-radius: 12px;
    }

    div[data-testid="stMetricLabel"] {
        color: #94a3b8;
    }

    div[data-testid="stMetricValue"] {
        color: #f8fafc;
    }

    .stButton > button {
        background-color: #16a34a;
        color: white;
        border: none;
        border-radius: 9px;
        font-weight: 650;
        padding: 10px;
    }

    .stButton > button:hover {
        background-color: #15803d;
        color: white;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ==========================================================
# LOAD DATASET
# ==========================================================

@st.cache_data
def get_data():

    df = load_data()

    df["connectionTime"] = pd.to_datetime(
        df["connectionTime"],
        errors="coerce"
    )

    df["disconnectTime"] = pd.to_datetime(
        df["disconnectTime"],
        errors="coerce"
    )

    df["kWhDelivered"] = pd.to_numeric(
        df["kWhDelivered"],
        errors="coerce"
    )

    return df


try:
    df = get_data()

except Exception as error:
    st.error(f"Unable to load the dataset: {error}")
    st.stop()


# ==========================================================
# HEADER
# ==========================================================

st.markdown(
    '<div class="main-title">⚡ EV Charging Energy Forecast</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="subtitle">
        Predict electric vehicle charging energy using historical
        charging behavior, user patterns and time-based features.
    </div>
    """,
    unsafe_allow_html=True
)

st.caption(
    "Machine Learning | Random Forest Regression | "
    "Energy prediction in kWh"
)

st.divider()


# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.title("⚡ Forecast Controls")

st.sidebar.markdown(
    "Select a user and provide the expected charging time."
)

available_users = sorted(
    df["userID"].dropna().unique().tolist(),
    key=str
)

if not available_users:
    st.error("No valid users are available in the dataset.")
    st.stop()

selected_user = st.sidebar.selectbox(
    "Select EV User",
    available_users
)

st.sidebar.divider()

st.sidebar.markdown("### Charging Details")

today = datetime.now().date()

prediction_date = st.sidebar.date_input(
    "Expected charging date",
    value=today
)

prediction_clock = st.sidebar.time_input(
    "Expected plug-in time (IST)",
    value=datetime.now().time().replace(
        second=0,
        microsecond=0
    )
)

st.sidebar.caption(
    "Time is entered in India Standard Time (IST). "
    "It will be converted to UTC for model prediction."
)

predict_button = st.sidebar.button(
    "⚡ Generate Prediction",
    use_container_width=True,
    type="primary"
)


# ==========================================================
# DATASET OVERVIEW
# ==========================================================

st.markdown(
    '<div class="section-title">Dataset Overview</div>',
    unsafe_allow_html=True
)

total_sessions = len(df)
total_users = df["userID"].nunique()
average_energy = df["kWhDelivered"].mean()

total_sites = (
    df["siteID"].nunique()
    if "siteID" in df.columns
    else 0
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Charging Sessions",
    f"{total_sessions:,}"
)

col2.metric(
    "Registered Users",
    f"{total_users:,}"
)

col3.metric(
    "Average Energy",
    f"{average_energy:.2f} kWh"
)

col4.metric(
    "Charging Sites",
    f"{total_sites:,}"
)

st.divider()


# ==========================================================
# PREDICTION
# ==========================================================

if predict_button:

    st.markdown(
        '<div class="section-title">Prediction Results</div>',
        unsafe_allow_html=True
    )

    try:

        # Convert Indian local time to UTC.
        local_datetime = pd.Timestamp(
            datetime.combine(
                prediction_date,
                prediction_clock
            )
        ).tz_localize("Asia/Kolkata")

        prediction_datetime_utc = (
            local_datetime.tz_convert("UTC")
        )

        with st.spinner(
            "Analyzing historical charging patterns..."
        ):

            result = generate_prediction(
                selected_user,
                prediction_datetime_utc
            )

        prediction = float(result["prediction"])

        st.success(
            "Energy prediction generated successfully."
        )

        # --------------------------------------------------
        # PREDICTION RESULT CARD
        # --------------------------------------------------

        st.markdown(
            f"""
            <div class="prediction-card">
                <div class="prediction-label">
                    PREDICTED ENERGY CONSUMPTION
                </div>

                <div class="prediction-value">
                    {prediction:.2f} kWh
                </div>

                <div class="prediction-label">
                    Random Forest Regression
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        # --------------------------------------------------
        # USER CHARGING INSIGHTS
        # --------------------------------------------------

        st.markdown(
            '<div class="section-title">User Charging Insights</div>',
            unsafe_allow_html=True
        )

        metric1, metric2, metric3, metric4 = st.columns(4)

        metric1.metric(
            "Completed Sessions",
            f"{result['history_count']:,}"
        )

        metric2.metric(
            "User Average",
            f"{result['user_mean']:.2f} kWh"
        )

        metric3.metric(
            "User Median",
            f"{result['user_median']:.2f} kWh"
        )

        metric4.metric(
            "Last Session",
            f"{result['last_session_energy']:.2f} kWh"
        )

        # --------------------------------------------------
        # CHARGING SITE INSIGHTS
        # --------------------------------------------------

        st.markdown(
            '<div class="section-title">Charging Site Insights</div>',
            unsafe_allow_html=True
        )

        site_col1, site_col2 = st.columns(2)

        site_col1.metric(
            "Site Average Energy",
            f"{result['site_mean']:.2f} kWh"
        )

        site_col2.metric(
            "Site Median Energy",
            f"{result['site_median']:.2f} kWh"
        )

        # --------------------------------------------------
        # RECENT CHARGING HISTORY
        # --------------------------------------------------

        recent_sessions = result["recent_sessions"].copy()

        st.markdown(
            '<div class="section-title">Recent Charging History</div>',
            unsafe_allow_html=True
        )

        if not recent_sessions.empty:

            recent_sessions = recent_sessions.sort_values(
                "connectionTime",
                ascending=False
            )

            display_columns = [
                column
                for column in [
                    "connectionTime",
                    "disconnectTime",
                    "kWhDelivered",
                    "siteID"
                ]
                if column in recent_sessions.columns
            ]

            st.dataframe(
                recent_sessions[display_columns].rename(
                    columns={
                        "connectionTime": "Plug-in Time",
                        "disconnectTime": "Disconnect Time",
                        "kWhDelivered": "Energy (kWh)",
                        "siteID": "Site ID"
                    }
                ),
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info("No recent charging history is available.")

        # --------------------------------------------------
        # RECENT ENERGY CONSUMPTION CHART
        # --------------------------------------------------

        if len(recent_sessions) > 1:

            chart_data = recent_sessions[
                ["connectionTime", "kWhDelivered"]
            ].copy()

            chart_data["connectionTime"] = pd.to_datetime(
                chart_data["connectionTime"],
                errors="coerce"
            )

            chart_data["kWhDelivered"] = pd.to_numeric(
                chart_data["kWhDelivered"],
                errors="coerce"
            )

            chart_data = (
                chart_data
                .dropna()
                .sort_values("connectionTime")
            )

            if not chart_data.empty:

                st.markdown(
                    "#### Recent Energy Consumption"
                )

                st.line_chart(
                    chart_data,
                    x="connectionTime",
                    y="kWhDelivered",
                    use_container_width=True
                )

        # --------------------------------------------------
        # PREDICTION TIMESTAMP
        # --------------------------------------------------

        st.caption(
            "Prediction time (IST): "
            f"{local_datetime.strftime('%d %b %Y, %I:%M %p')}"
        )

        st.caption(
            "Prediction time (UTC): "
            f"{prediction_datetime_utc.strftime('%Y-%m-%d %H:%M:%S %Z')}"
        )

    except ValueError as error:

        st.warning(
            f"Unable to generate prediction: {error}"
        )

    except Exception as error:

        st.error(
            f"An unexpected error occurred: {error}"
        )


# ==========================================================
# ENERGY CONSUMPTION ANALYSIS
# ==========================================================

st.divider()

st.markdown(
    '<div class="section-title">Energy Consumption Analysis</div>',
    unsafe_allow_html=True
)

chart_col1, chart_col2 = st.columns(2)

# ----------------------------------------------------------
# ENERGY DISTRIBUTION
# ----------------------------------------------------------

with chart_col1:

    st.markdown("#### Energy Distribution")

    energy_data = (
        df["kWhDelivered"]
        .dropna()
    )

    if not energy_data.empty:

        histogram_data = pd.DataFrame({
            "Energy (kWh)": energy_data
        })

        st.bar_chart(
            histogram_data["Energy (kWh)"].value_counts(
                bins=15,
                sort=False
            ).sort_index(),
            use_container_width=True
        )

# ----------------------------------------------------------
# MONTHLY AVERAGE ENERGY
# ----------------------------------------------------------

with chart_col2:

    st.markdown("#### Average Energy by Month")

    monthly_data = df.dropna(
        subset=["connectionTime", "kWhDelivered"]
    ).copy()

    monthly_data["Month"] = (
        monthly_data["connectionTime"].dt.month
    )

    monthly_average = (
        monthly_data
        .groupby("Month")["kWhDelivered"]
        .mean()
    )

    if not monthly_average.empty:

        st.bar_chart(
            monthly_average,
            use_container_width=True
        )


# ==========================================================
# MODEL COMPARISON
# ==========================================================

st.divider()

st.markdown(
    '<div class="section-title">Model Performance Comparison</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    The project evaluates two regression models:

    - Random Forest Regressor
    - Long Short-Term Memory (LSTM)
    
    Random Forest is used for live dashboard predictions
    because it performed better on the held-out test dataset.
    LSTM is included as a comparison model.
    """
)

comparison_data = pd.DataFrame(
    {
        "Random Forest": [4.4257, 7.1773, 0.6694],
        "LSTM": [9.2693, 12.1393, 0.0544]
    },
    index=["MAE", "RMSE", "R²"]
)

st.dataframe(
    comparison_data,
    use_container_width=True
)

metric_col1, metric_col2 = st.columns(2)

with metric_col1:

    st.markdown("#### MAE Comparison")

    st.bar_chart(
        comparison_data.loc[["MAE"]].T,
        use_container_width=True
    )

with metric_col2:

    st.markdown("#### RMSE Comparison")

    st.bar_chart(
        comparison_data.loc[["RMSE"]].T,
        use_container_width=True
    )


# ==========================================================
# MODEL INFORMATION
# ==========================================================

st.divider()

with st.expander("About the Machine Learning Models"):

    st.markdown(
        """
        ### 1. Random Forest Regressor

        The Random Forest model is used by the application
        to generate live energy predictions.

        **Input features**

        - Five most recent completed charging sessions.
        - Historical user energy consumption.
        - Charging-site historical statistics.
        - Time-based and calendar features.
        - Number of active charging sessions.

        ### 2. LSTM Model

        Long Short-Term Memory is a recurrent neural network
        designed to learn patterns from sequential data.

        In this project, LSTM is trained and evaluated as a
        comparison model. It is not currently used for
        live dashboard predictions.

        ### Model comparison

        | Metric | Random Forest | LSTM |
        |---|---:|---:|
        | MAE | 4.4257 | 9.2693 |
        | RMSE | 7.1773 | 12.1393 |
        | R² | 0.6694 | 0.0544 |

        **Limitations**

        - Models were trained using data from one charging site.
        - Prediction quality depends on historical user data.
        - Performance may vary for unusual charging behavior.
        - Predictions are estimates, not guaranteed energy values.
        """
    )


# ==========================================================
# FOOTER
# ==========================================================

st.divider()

st.markdown(
    """
    <div style="
        text-align:center;
        color:#94a3b8;
        font-size:13px;
    ">
        EV Charging Energy Forecasting
        <br>
        Python · Scikit-learn · TensorFlow · Streamlit
        <br>
        Academic Machine Learning Project
    </div>
    """,
    unsafe_allow_html=True
)
