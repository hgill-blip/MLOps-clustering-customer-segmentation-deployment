""" 
app.py — Flask REST API for the churn prediction service. 
"""

import os
import pickle
import pandas as pd
from flask import Flask, jsonify, request
try:
    from src.utils.config import load_config
except ModuleNotFoundError:
    from utils.config import load_config


app = Flask(__name__) # appication object

# ---- Load models at startup ----



MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

models = {}

for file in os.listdir(MODEL_DIR):
    if file.endswith(".pkl"):
        path = os.path.join(MODEL_DIR, file)

        with open(path, "rb") as f:
            models[file] = pickle.load(f)

print(f"Loaded {len(models)} models from {MODEL_DIR}")


# ---- Feature definitions ---- 

#NUMERICAL_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"] 
#CATEGORICAL_FEATURES = [ 

#"gender", "SeniorCitizen", "Partner", "Dependents", 
#"PhoneService", "MultipleLines", "InternetService", 
#"OnlineSecurity", "OnlineBackup", "DeviceProtection", 
#"TechSupport", "StreamingTV", "StreamingMovies", 
#"Contract", "PaperlessBilling", "PaymentMethod", 
#] 

#REQUIRED_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES



cfg = load_config("config/default.yaml")
REQUIRED_FEATURES = cfg["features"]["clustering"]


#---- Endpoints ---- 

# ---- Health endpoint ----
@app.route("/health", methods=["GET"]) #decorator

def health():

    return jsonify({"status": "ok"})

#---- Predict Endpoint ----

#@app.route("/v1/predict", methods=["POST"]) # client is sending data to the server

#def predict_v1(): 

 #   """Accept customer data as JSON, return a prediction from model v1.""" 

 #   json_data = request.get_json() 
 #   if not json_data: 
 #       return jsonify({"error": "No input data provided"}), 400 

    # Convert to DataFrame (single row) 
    
#    input_df = pd.DataFrame([json_data])

#    try: 
#        yhat = model_v1.predict(input_df[REQUIRED_FEATURES]) 
#        proba = model_v1.predict_proba(input_df[REQUIRED_FEATURES]) 
#    except Exception as e: 
#        return jsonify({"error": str(e)}), 500 

#    return jsonify({ 
#        "prediction": "Yes" if yhat[0] == 1 else "No", 
#        "probability": float(proba[0][yhat[0]]), 
#        "model_version": "v1", 

#        }) 


# ---- Run server ----

if __name__ == "__main__": #starts development server
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=True, host="0.0.0.0", port=port)