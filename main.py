import joblib
import pandas as pd

from fastapi import FastAPI, Request, UploadFile, File
from fastapi.templating import Jinja2Templates
from fastapi.responses import FileResponse

app = FastAPI()


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

model = joblib.load("fraud_model.pkl")


# ==========================================
# HTML TEMPLATES
# ==========================================

templates = Jinja2Templates(directory="templates")


# ==========================================
# HOME PAGE
# ==========================================

@app.get("/")
async def home(request: Request):

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )


# ==========================================
# PREDICTION
# ==========================================

@app.post("/predict")
async def predict(
    request: Request,
    file: UploadFile = File(...)
):

    # ==========================================
    # READ UPLOADED CSV
    # ==========================================

    data = pd.read_csv(file.file)


    # ==========================================
    # EXPECTED MODEL FEATURES
    # ==========================================

    expected_features = [
        "Time",
        "V1",
        "V2",
        "V3",
        "V4",
        "V5",
        "V6",
        "V7",
        "V8",
        "V9",
        "V10",
        "V11",
        "V12",
        "V13",
        "V14",
        "V15",
        "V16",
        "V17",
        "V18",
        "V19",
        "V20",
        "V21",
        "V22",
        "V23",
        "V24",
        "V25",
        "V26",
        "V27",
        "V28",
        "Amount"
    ]


    # ==========================================
    # CHECK REQUIRED COLUMNS
    # ==========================================

    missing_columns = [
        column
        for column in expected_features
        if column not in data.columns
    ]

    if missing_columns:

        return {
            "error": "The uploaded CSV file is missing required columns.",
            "missing_columns": missing_columns
        }


    # ==========================================
    # SELECT MODEL FEATURES
    # ==========================================

    X = data[expected_features]


    # ==========================================
    # MAKE PREDICTIONS
    # ==========================================

    predictions = model.predict(X)

    # Probability that transaction is fraudulent
    fraud_probabilities = model.predict_proba(X)[:, 1]


    # ==========================================
    # CREATE RESULTS
    # ==========================================

    results = []

    for i in range(len(data)):

        prediction = int(predictions[i])

        # Convert probability to percentage
        fraud_probability = float(
            fraud_probabilities[i] * 100
        )


        # ==========================================
        # STATUS
        # ==========================================

        if prediction == 1:
            status = "Fraudulent"
        else:
            status = "Legitimate"


        # ==========================================
        # RISK LEVEL
        # ==========================================

        if fraud_probability >= 50:
            risk = "High Risk"

        elif fraud_probability >= 10:
            risk = "Medium Risk"

        else:
            risk = "Low Risk"


        # ==========================================
        # CREATE TRANSACTION RECORD
        # ==========================================

        results.append({

            # Original row/transaction number
            "transaction": i + 1,

            # Time from original dataset
            "time": data.iloc[i]["Time"],

            # Transaction amount
            "amount": round(
                float(data.iloc[i]["Amount"]),
                2
            ),

            # Model prediction
            "prediction": prediction,

            # Human-readable status
            "status": status,

            # Fraud probability
            "probability": round(
                fraud_probability,
                8
            ),

            # Risk level
            "risk": risk
        })


    # ==========================================
    # SUMMARY
    # ==========================================

    total_transactions = len(results)

    fraudulent_transactions = sum(
        1
        for result in results
        if result["prediction"] == 1
    )

    legitimate_transactions = (
        total_transactions -
        fraudulent_transactions
    )


    # ==========================================
    # FRAUD RATE
    # ==========================================

    if total_transactions > 0:

        fraud_rate = (
            fraudulent_transactions /
            total_transactions
        ) * 100

    else:

        fraud_rate = 0


    fraud_rate = round(fraud_rate, 2)


    # ==========================================
    # SAVE COMPLETE RESULTS
    # ==========================================

    download_data = pd.DataFrame(results)

    download_data.to_csv(
        "prediction_results.csv",
        index=False
    )


    # ==========================================
    # DISPLAY RESULTS
    # ==========================================

    # Display first 500 transactions
    # The downloadable CSV contains ALL transactions

    displayed_results = results[:500]


    # ==========================================
    # RESULTS PAGE
    # ==========================================

    return templates.TemplateResponse(

        request=request,

        name="results.html",

        context={

            "request": request,

            "results": displayed_results,

            "total_transactions":
                total_transactions,

            "legitimate_transactions":
                legitimate_transactions,

            "fraudulent_transactions":
                fraudulent_transactions,

            "fraud_rate":
                fraud_rate
        }
    )


# ==========================================
# DOWNLOAD RESULTS
# ==========================================

@app.get("/download")
async def download_results():

    return FileResponse(

        path="prediction_results.csv",

        filename="fraud_detection_results.csv",

        media_type="text/csv"
    )