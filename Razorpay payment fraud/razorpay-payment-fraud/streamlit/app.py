import streamlit as st
import numpy as np
import joblib
import json
import os
import plotly.graph_objects as go

# ==========================================
# Page Configuration
# ==========================================

st.set_page_config(
    page_title="Razorpay Payment Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# ==========================================
# Load Model
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "..", "models", "payment_fraud_model.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "..", "models", "fraud_metrics.json")


@st.cache_resource
def load_model():

    model = joblib.load(MODEL_PATH)

    with open(METRICS_PATH) as f:
        metrics = json.load(f)

    return model, metrics


model, metrics = load_model()

FEATURES = metrics["features"]
THRESHOLD = metrics["threshold"]

# ==========================================
# Title
# ==========================================

st.title("💳 Razorpay Payment Fraud Detection")

st.caption(
    "XGBoost | Feature Engineering | SMOTETomek | FastAPI | Streamlit"
)

# ==========================================
# Metrics
# ==========================================

c1,c2,c3,c4 = st.columns(4)

c1.metric("AUC-PR", metrics["auc_pr"])
c2.metric("AUC-ROC", metrics["auc_roc"])
c3.metric("Recall", metrics["recall"])
c4.metric("Threshold", metrics["threshold"])

st.divider()

# ==========================================
# Input Section
# ==========================================

left,right = st.columns(2)

with left:

    amount = st.number_input(
        "Transaction Amount (₹)",
        min_value=1.0,
        max_value=300000.0,
        value=1500.0
    )

    mcc = st.slider(
        "Merchant Risk Score",
        0.0,
        1.0,
        0.10
    )

    channel = st.selectbox(
        "Channel",
        ["App","Web","UPI","POS"]
    )

    hour = st.slider(
        "Hour",
        0,
        23,
        12
    )

with right:

    day = st.slider(
        "Day of Week",
        0,
        6,
        1
    )

    new_device = st.checkbox("New Device")

    international = st.checkbox("International")

    emv = st.checkbox("EMV Enabled",True)

    cvv = st.checkbox("CVV Mismatch")

    address = st.checkbox("Address Mismatch")

    declines = st.number_input(
        "Previous Declines",
        0,
        20,
        0
    )

# ==========================================
# Feature Engineering
# ==========================================

def build_features():

    amount_log=np.log1p(amount)

    amount_sqrt=np.sqrt(amount)

    is_micro=int(amount<5)

    is_large=int(amount>50000)

    is_round=int(amount==round(amount,-3))

    amount_bin=np.digitize(amount,[5,500,5000,50000])

    hour_bucket=np.digitize(hour,[5,9,17,21])

    late=int(hour>=23 or hour<=3)

    business=int(9<=hour<=17)

    night=int(hour>=22 or hour<=5)

    weekend=int(day>=5)

    both_bad=int(cvv and address)

    any_fail=int(cvv or address)

    emv_absent=1-int(emv)

    mcc_tier=np.digitize(mcc,[0.1,0.2,0.35])

    intl_new=int(international)*int(new_device)

    high_new=is_large*int(new_device)

    amt_x=amount_log*mcc

    night_new=late*int(new_device)

    decline=int(declines>0)

    repeat=int(declines>=2)

    channel_risk={

        "Web":0.18,

        "App":0.12,

        "UPI":0.10,

        "POS":0.04

    }

    data={

        "amount":amount,

        "amount_log":amount_log,

        "amount_sqrt":amount_sqrt,

        "is_micro_txn":is_micro,

        "is_large_txn":is_large,

        "is_round_amt":is_round,

        "amount_bin":amount_bin,

        "hour":hour,

        "hour_bucket":hour_bucket,

        "is_late_night":late,

        "is_business_hr":business,

        "day_of_week":day,

        "is_night":night,

        "is_weekend":weekend,

        "is_new_device":int(new_device),

        "is_international":int(international),

        "is_emv":int(emv),

        "cvv_mismatch":int(cvv),

        "address_mismatch":int(address),

        "prev_declines_24h":declines,

        "mcc_risk_score":mcc,

        "mcc_risk_tier":mcc_tier,

        "cvv_addr_both_bad":both_bad,

        "any_verification_fail":any_fail,

        "is_emv_absent":emv_absent,

        "intl_new_device":intl_new,

        "high_amt_new_device":high_new,

        "amt_x_mcc_risk":amt_x,

        "night_new_device":night_new,

        "decline_flag":decline,

        "repeat_decliner":repeat,

        "channel_risk":channel_risk[channel]

    }

    return np.array([[data[f] for f in FEATURES]])

# ==========================================
# Prediction
# ==========================================

if st.button("🚀 Predict Fraud", use_container_width=True):

    X = build_features()

    probability = float(model.predict_proba(X)[0][1])

    prediction = probability >= THRESHOLD

    if probability >= THRESHOLD*1.5:

        color="red"

        decision="🚫 BLOCK"

    elif probability >= THRESHOLD:

        color="orange"

        decision="🟠 REVIEW"

    else:

        color="green"

        decision="✅ APPROVE"

    st.divider()

    c1,c2 = st.columns([1,1])

    with c1:

        st.metric(
            "Fraud Probability",
            f"{probability*100:.2f}%"
        )

        st.metric(
            "Decision",
            decision
        )

        st.metric(
            "Threshold",
            round(THRESHOLD,4)
        )

    with c2:

        fig = go.Figure(go.Indicator(

            mode="gauge+number",

            value=probability*100,

            title={"text":"Fraud Score (%)"},

            gauge={

                "axis":{"range":[0,100]},

                "bar":{"color":color}

            }

        ))

        fig.update_layout(height=320)

        st.plotly_chart(fig,use_container_width=True)

    if prediction:

        st.error("🚨 Fraudulent Transaction Detected")

    else:

        st.success("✅ Legitimate Transaction")