\# EstateVision 🏠  

End-to-End Housing Price Prediction Pipeline



EstateVision is a machine learning project that builds, evaluates, and saves a production-ready regression model for predicting median house prices using structured housing data.  

The project follows industry-standard ML practices such as stratified sampling, preprocessing pipelines, model evaluation, and artifact persistence.



---



\## 📌 Project Overview



The goal of this project is to predict median house values based on numerical and categorical features such as income, location, and proximity to the ocean.



Key highlights:

\- Stratified train–test split based on income categories

\- Separate preprocessing for numerical and categorical features

\- Scikit-learn Pipeline and ColumnTransformer

\- Random Forest regression model

\- RMSE used for evaluation

\- Trained model and preprocessing pipeline saved for reuse



---



\## 📂 Project Structure



Project\_1\_EstateVision/

│

├── EstateVision.py        # Training, evaluation, and saving script

├── housing.csv            # Dataset (CSV format)

├── model.pkl              # Saved trained model

├── pipeline.pkl           # Saved preprocessing pipeline

└── README.md              # Project documentation



---



\## 📊 Dataset



\- File: housing.csv  

\- Target variable: median\_house\_value  

\- Categorical feature: ocean\_proximity  

\- Numerical features: All remaining columns  

\- Stratification feature: median\_income (binned into income categories)



---



\## ⚙️ Workflow Explanation



\### 1. Data Loading

The dataset is loaded relative to the script location to avoid working-directory issues.



\### 2. Stratified Train–Test Split

Income is discretized into categories to ensure fair representation of different income groups in both training and test sets.



\### 3. Data Preprocessing

\- Numerical features  

&nbsp; - Missing values → median imputation  

&nbsp; - Feature scaling → standardization  



\- Categorical features  

&nbsp; - One-hot encoding  

&nbsp; - Unknown categories safely ignored  



All preprocessing is handled through a single unified pipeline.



\### 4. Model Training

A RandomForestRegressor is trained on the prepared data.



\### 5. Evaluation

Model performance is evaluated on the test set using Root Mean Squared Error (RMSE).



\### 6. Saving Artifacts

\- Trained model → model.pkl  

\- Preprocessing pipeline → pipeline.pkl  



These artifacts can be directly loaded later for inference or further experimentation.



---



\## 🧪 Evaluation Metric



\- RMSE (Root Mean Squared Error)  

Lower RMSE indicates better prediction accuracy.



---



\## ▶️ How to Run



\### Prerequisites

Install required libraries:



pip install pandas numpy scikit-learn joblib



\### Run the Training Script



python EstateVision.py



The script will:

\- Train the model

\- Print test RMSE

\- Save the model and pipeline



---



\## 📦 Saved Outputs



After successful execution:

\- model.pkl → trained Random Forest model  

\- pipeline.pkl → preprocessing pipeline  



These can be reused without retraining.



---



\## 🚀 Future Improvements



\- Hyperparameter tuning (GridSearchCV / RandomizedSearchCV)

\- Cross-validation

\- Feature importance analysis

\- Model versioning

\- Deployment via REST API (FastAPI / Flask)



---



\## 🧠 Key Takeaway



This project is not just a model — it is a reproducible machine learning pipeline that follows best practices and avoids common beginner mistakes such as data leakage and inconsistent preprocessing.



