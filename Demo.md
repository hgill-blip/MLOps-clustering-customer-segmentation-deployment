# Quick Demo Setup End-to-End

## 1. Open the Project

**Command:**
cd /workspaces/cmpt2500w26-project-pipeline-pirates  
pwd  
ls  

**Why this step is used:**  
This opens the project folder and confirms that you are in the correct repository before running any commands.

---

## 2. Create and Activate the Virtual Environment

**Command:**
make venv  
source .venv/bin/activate  

**Why this step is used:**  
This creates the project environment, installs dependencies, and activates the environment so the project uses the correct Python setup.

---

## 3. Pull Versioned Data and Artifacts

**Command:**
dvc remote modify origin --local access_key_id  < key >
dvc remote modify origin --local secret_access_key < key >


make dvc-pull  

**Why this step is used:**  
This pulls the required versioned data and artifacts tracked by DVC.

---

## 4. Run the Full ML Pipeline

**Command:**
make all  

**Why this step is used:**  
This runs the full machine learning pipeline, including preprocessing, feature engineering, training, tuning, promotion, and visuals.

---

## 5. Run Tests

**Command:**
make tests  

**Why this step is used:**  
This runs the API test suite to verify that the serving layer is working correctly.

---

## 6. Start All Docker Services

**Command:**
docker compose up --build 

**Why this step is used:**  
This starts the full containerized stack, including the API(5000), MLflow(5001), Prometheus(9090),metrics(8002) and Grafana(3000).

---

## 7. Verify Containers Are Running

**Command:**
docker compose ps  

**Why this step is used:**  
This checks whether all Docker containers are running successfully.

---

## 8. Access the Services in the Browser

**Command:**  
API -> http://localhost:5000  
Swagger Docs -> http://localhost:5000/apidocs/  
MLflow -> http://localhost:5001  
Prometheus -> http://localhost:9090  
Grafana -> http://localhost:3000  

**Why this step is used:**  
This helps verify that each service is accessible and working in the browser.

---

## 9. Run Predictions Using Swagger

**Command:**  
1. Open /apidocs/  
2. Use /v1/predict or /v2/predict  
3. Click Try it out  
4. Send one valid request  
5. Send one invalid request  

**Why this step is used:**  
Swagger is the easiest way to test the API interactively and generate both successful and failed traffic.

---

## 10. Run a Valid Prediction Using curl

**Command:**  
curl -X POST http://localhost:5000/v1/predict \  
  -H "Content-Type: application/json" \  
  -d '{  
    "anytime_loyal": 1,  
    "app_freq": 0.5,  
    "appointment_count": 3,  
    "both_pay_mean": 350,  
    "both_pay_sum": 700,  
    "car_age": 5,  
    "cost_mean": 450,  
    "cost_sum": 900,  
    "cust_pay_freq": 2,  
    "cust_pay_mean": 250,  
    "cust_pay_sum": 500,  
    "dealer_name": "Go Honda",  
    "make_match": 1,  
    "mean_distance": 12,  
    "median_distance": 10,  
    "warr_pay_freq": 1,  
    "warr_pay_mean": 200,  
    "warr_pay_sum": 200  
  }'  
echo  

**Why this step is used:**  
This sends a valid request directly from the terminal to test the prediction endpoint and generate successful traffic.

---

## 11. Run an Invalid Prediction Using curl

**Command:**  
curl -X POST http://localhost:5000/v1/predict \  
  -H "Content-Type: application/json" \  
  -d '{}'  
echo  

**Why this step is used:**  
This sends an invalid request directly from the terminal to test how the API handles bad user input and validation errors.

---

## 12. Check Logs

**Command:**  
cat logs/api.log  

**Why this step is used:**  
This shows the API log file and helps verify request activity and errors.

---

## 13. Check Live Logs

**Command:**  
tail -f logs/api.log  

**Why this step is used:**  
This streams logs live so you can see new events as requests happen.

---

## 14. Open Prometheus and Check Metrics

**Command:**  
prediction_requests_total  
active_models_loaded  
prediction_duration_seconds_count  

**Why this step is used:**  
These Prometheus queries help verify traffic, model availability, and latency metrics.

---

## 15. Open Grafana

**Command:**  
Open port 3000 and view dashboards  

**Why this step is used:**  
Grafana is used to visualize the Prometheus metrics in dashboards and graphs.

---

## 16. Generate Drift Report

**Command:**  
python src/drift.py --config config/default.yaml  

**Why this step is used:**  
This generates the drift report to help detect changes in the data distribution over time.

---

## 17. Open Google Cloud Deployment

**Command:**  
 
https://clustering-prediction-api-860550709582.us-central1.run.app/apidocs/

Show root endpoint or health endpoint  

**Why this step is used:**  
This verifies that the API also works in the cloud, not only locally.

---

## 18. Optional CI/CD Step

**Command:**  
git status  
git add .  
git commit -m "Small demo update"  
git push origin main
 

**Why this step is used:**  
This shows that a small code change can trigger the CI/CD pipeline automatically.

---

## 19. Stop All Services

**Command:**  
docker compose down  

**Why this step is used:**  
This cleanly stops the full Docker Compose stack after testing is complete.