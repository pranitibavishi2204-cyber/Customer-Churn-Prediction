# Customer Churn Prediction

## Project Overview
Customer Churn Prediction is a Machine Learning project that predicts whether a telecom customer is likely to leave a company's services or continue using them.

The project uses customer information and service details to generate churn predictions through an interactive web application.

## Features
- Customer data preprocessing and cleaning.
- Handling missing values.
- Training and comparison of multiple Machine Learning models.
- Customer churn prediction through an interactive interface.
- Web application deployment using Streamlit.

## Machine Learning Models
The following algorithms were implemented and compared:
1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier

The model with the best F1 score(ie Logistic Regression) was selected for the final application.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Pickle
- GitHub

## Project Files
- `app.py` – Streamlit web application.
- `requirements.txt` – Project dependencies.
- `churn_model.pkl` – Trained Machine Learning model.
- `churn_imputer.pkl` – Saved missing-value imputer.
- `feature_columns.pkl` – Training feature names.
- `category_levels.pkl` – Original categorical feature information.

## How to Run the Project Locally

1. Clone the repository:
   `git clone https://github.com/pranitibavishi2204-cyber/Customer-Churn-Prediction.git`

2. Open the project folder:
   `cd Customer-Churn-Prediction`

3. Install dependencies:
   `pip install -r requirements.txt`

4. Run the Streamlit application:
   `streamlit run app.py`

## Application
The application allows users to enter customer details and receive a prediction indicating whether the customer is likely to churn or stay.

https://customer-churn-prediction-mdtcvovsqjfk9xtgvt5xmu.streamlit.app/
