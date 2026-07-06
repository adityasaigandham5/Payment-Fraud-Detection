from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import joblib
import json
import os
import time

# ==========================================
# FastAPI App
# ==========================================

app = FastAPI(
    title="Razorpay Payment Fraud Detection API",
    version="1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================================
# Load Model
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "..",
    "models",
    "payment_fraud_model.pkl"
)

METRICS_PATH = os.path.join(
    BASE_DIR,
    "..",
    "models",
    "fraud_metrics.json"
)

model = joblib.load(MODEL_PATH)

with open(METRICS_PATH) as f:
    metrics = json.load(f)

FEATURES = metrics["features"]
THRESHOLD = metrics["threshold"]

# ==========================================
# Input Schema
# ==========================================

class Payment(BaseModel):

    amount: float

    mcc_risk_score: float

    is_new_device: int

    is_international: int

    is_emv: int

    cvv_mismatch: int

    address_mismatch: int

    prev_declines_24h: int

    hour: int

    day_of_week: int

    channel: str


# ==========================================
# Feature Engineering
# ==========================================

def create_features(p):

    amount_log = np.log1p(p.amount)

    amount_sqrt = np.sqrt(p.amount)

    is_micro = int(p.amount < 5)

    is_large = int(p.amount > 50000)

    is_round = int(p.amount == round(p.amount,-3))

    amount_bin = np.digitize(
        p.amount,
        [5,500,5000,50000]
    )

    hour_bucket = np.digitize(
        p.hour,
        [5,9,17,21]
    )

    is_late = int(
        p.hour >= 23 or p.hour <=3
    )

    is_business = int(
        9 <= p.hour <=17
    )

    is_night = int(
        p.hour >=22 or p.hour<=5
    )

    is_weekend = int(
        p.day_of_week>=5
    )

    both_bad = int(
        p.cvv_mismatch and p.address_mismatch
    )

    any_fail = int(
        p.cvv_mismatch or p.address_mismatch
    )

    emv_absent = 1-p.is_emv

    mcc_tier = np.digitize(
        p.mcc_risk_score,
        [0.1,0.2,0.35]
    )

    intl_new = (
        p.is_international *
        p.is_new_device
    )

    high_new = (
        is_large *
        p.is_new_device
    )

    amt_x = (
        amount_log *
        p.mcc_risk_score
    )

    night_new = (
        is_late *
        p.is_new_device
    )

    decline = int(
        p.prev_declines_24h>0
    )

    repeat = int(
        p.prev_declines_24h>=2
    )

    channel_risk = {

        "Web":0.18,

        "App":0.12,

        "UPI":0.10,

        "POS":0.04

    }

    feature_dict={

        "amount":p.amount,

        "amount_log":amount_log,

        "amount_sqrt":amount_sqrt,

        "is_micro_txn":is_micro,

        "is_large_txn":is_large,

        "is_round_amt":is_round,

        "amount_bin":amount_bin,

        "hour":p.hour,

        "hour_bucket":hour_bucket,

        "is_late_night":is_late,

        "is_business_hr":is_business,

        "day_of_week":p.day_of_week,

        "is_night":is_night,

        "is_weekend":is_weekend,

        "is_new_device":p.is_new_device,

        "is_international":p.is_international,

        "is_emv":p.is_emv,

        "cvv_mismatch":p.cvv_mismatch,

        "address_mismatch":p.address_mismatch,

        "prev_declines_24h":p.prev_declines_24h,

        "mcc_risk_score":p.mcc_risk_score,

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

        "channel_risk":channel_risk.get(
            p.channel,
            0.10
        )

    }

    return np.array([
        [feature_dict[f] for f in FEATURES]
    ])

# ==========================================
# Home
# ==========================================

@app.get("/")
def home():

    return {

        "project":"Razorpay Payment Fraud Detection",

        "status":"Running",

        "model":"XGBoost",

        "auc_pr":metrics["auc_pr"]

    }

# ==========================================
# Prediction API
# ==========================================

@app.post("/predict")
def predict(payment: Payment):

    start=time.time()

    X=create_features(payment)

    probability=float(
        model.predict_proba(X)[0][1]
    )

    fraud=probability>=THRESHOLD

    latency=round(
        (time.time()-start)*1000,
        2
    )

    if probability>=THRESHOLD*1.5:

        risk="CRITICAL"

        action="BLOCK"

    elif probability>=THRESHOLD:

        risk="HIGH"

        action="BLOCK"

    elif probability>=THRESHOLD*0.5:

        risk="MEDIUM"

        action="REVIEW"

    else:

        risk="LOW"

        action="APPROVE"

    return{

        "fraud_probability":round(
            probability,
            4
        ),

        "prediction":

        "Fraud"

        if fraud

        else

        "Legitimate",

        "risk_level":risk,

        "recommended_action":action,

        "threshold":THRESHOLD,

        "latency_ms":latency

    }