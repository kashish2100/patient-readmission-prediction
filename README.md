# patient-readmission-prediction
End-to-end machine learning project predicting 30-day hospital readmission risk for diabetic patients using the UCI Diabetes 130-US Hospitals dataset. Covers data cleaning, feature engineering, handling class imbalance with SMOTE, model training with Gradient Boosting.

## 1. Dataset
- Source: UCI Machine Learning Repository — Diabetes 130-US Hospitals (id=296)
- Original size: 101,766 rows × 48 columns
- After cleaning: 99,492 rows × 19 features
- Target column: `readmitted` converted to binary `target`
    - 1 = readmitted within 30 days (<30)
    - 0 = not readmitted (NO or >30)
- Class imbalance: only 11.2% of patients were readmitted
- 
## 2. Data Cleaning
- Dropped high-null columns: weight (97% missing), 
  payer_code, medical_specialty (50% missing)
- Dropped diagnosis code columns: diag_1, diag_2, diag_3
- Dropped zero-variance columns: examide, citoglipton, 
  metformin-rosiglitazone (only 1 unique value)
- max_glu_serum and A1Cresult filled with "Not Tested" 
  because missing = test was never ordered (clinically meaningful)
- Dropped 1 invalid gender row ("Unknown/Invalid")
- 
## 3. Feature Engineering
- age_num: converted age brackets like "[70-80)" to numeric 
  midpoint (75) so the model can understand age as a number
- high_utilisation: 1 if a patient had more than 1 prior 
  inpatient stay OR emergency visit — past hospitalisation 
  predicts future readmission
- service_intensity: sum of lab procedures + procedures + 
  medications — captures how complex the patient's care was
- a1c_high: 1 if A1C result was >8 — indicates poorly 
  controlled diabetes, a known readmission risk factor
- on_insulin / on_metformin: 1 if patient was on that 
  medication — medication type signals disease severity
## 4. Preprocessing Pipeline
- ColumnTransformer applies different transformations to 
  different column types simultaneously
- Numeric columns: SimpleImputer (median) + StandardScaler
  — fills missing values then normalises to same scale
- Categorical columns: SimpleImputer (most frequent) + 
  OrdinalEncoder — fills missing then converts to numbers
- Binary columns: passthrough — already 0/1, no transformation needed
- Why OrdinalEncoder not OneHotEncoder: tree-based models 
  like GradientBoosting don't need one-hot encoding, 
  OrdinalEncoder is simpler and faster
- Why pipeline: structured, prevents data leakage, 
  reduces human error, reusable at inference time

## 5. Class Imbalance
- Only 11.2% of patients were readmitted — heavily imbalanced
- Accuracy paradox: a model predicting "Not Readmitted" 
  for everyone would still get 88% accuracy — misleading!
- SMOTE (Synthetic Minority Oversampling Technique): 
  generates synthetic samples of the minority class 
  (readmitted patients) to balance training data
- Applied inside the pipeline so test data is never touched

## 6. Evaluation & Threshold Tuning
- Default threshold 0.50 gave 89% accuracy but only 
  3% recall on readmitted patients — useless in practice
- Lowered threshold to 0.30 — recall improved to 28%
- Tradeoff: precision and accuracy dropped, but that is 
  acceptable in healthcare
- False negative (missing a sick patient) >> False positive 
  (flagging a healthy patient) in terms of real world cost

## 7. API
- FastAPI serves the model via POST /predict endpoint
- Input: 19 patient features as JSON
- Output: probability, risk tier (LOW/MODERATE/HIGH), 
  binary prediction
- Feature engineering (age_num, high_utilisation etc.) 
  must be replicated inside the API because the model 
  was trained on those engineered features, not raw inputs
- GET /health endpoint returns model status and threshold
