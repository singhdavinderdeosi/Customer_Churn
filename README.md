Customer Churn Prediction & Intelligence System



An end-to-end machine-learning and data-analytics application that identifies customers who are likely to churn. The project covers data loading, cleaning, exploratory analysis, feature preprocessing, model training, evaluation, explainability, single-customer prediction, batch prediction, and an interactive Streamlit dashboard.

Repository: Customer_Churn

Project Objective

Customer churn directly affects business growth and revenue. This project helps an organization:

Identify customers who are at high risk of leaving.

Understand the factors associated with churn.

Compare multiple classification algorithms.

Generate predictions for individual customers or complete CSV files.

Present model results and business insights through an interactive dashboard.

Support data-driven customer-retention strategies.

Key Features

Automated loading and validation of training and testing datasets.

Data cleaning, missing-value handling, and duplicate removal.

Exploratory data analysis with visual reports.

Numerical-feature scaling and categorical-feature encoding.

Training and comparison of multiple classification models.

Automatic selection and storage of the best-performing model.

Accuracy, precision, recall, F1-score, ROC-AUC, confusion matrix, and classification report.

Single-customer churn prediction through the Streamlit interface.

Batch prediction using uploaded CSV files.

Interactive charts, KPI cards, and model-performance dashboard.

Explainability utilities for understanding predictions.

Generated analytical summaries and structured logging.

Reusable preprocessing and prediction pipelines.

Machine-Learning Models

The training pipeline evaluates:

Logistic Regression

Decision Tree Classifier

Random Forest Classifier

The models are compared using classification metrics, and the best model is saved for use by the prediction application.

Dataset

The customer churn dataset contains customer demographic, subscription, engagement, payment, and support information.

Note on the train/test split: the source Kaggle files (`-training-master.csv` and `-testing-master.csv`) don't come from the same distribution — cross-validating on the training file alone showed ~0.90-0.99 balanced accuracy, while the "held-out" testing file showed only ~0.53-0.66 for the same fitted models. To get an honest, trustworthy evaluation, `src/data_loader.py` pools both files together and creates its own stratified 64% / 16% / 20% train / validation / test split. The validation split is used only to choose each model's classification threshold; the test split is touched exactly once, purely to report final metrics. After this fix, CV and test balanced accuracy agree within a point or two.

Important features include:

Feature

Description

CustomerID

Unique customer identifier

Age

Customer age

Gender

Customer gender

Tenure

Length of the customer relationship

Usage Frequency

Frequency of product or service usage

Support Calls

Number of support interactions

Payment Delay

Delay in customer payments

Subscription Type

Type of subscription plan

Contract Length

Duration of the customer contract

Total Spend

Total amount spent by the customer

Last Interaction

Time since the last interaction

Churn

Target variable indicating whether the customer churned

Technology Stack

Programming language: Python

Data processing: pandas, NumPy

Machine learning: scikit-learn

Model persistence: joblib

Data visualization: Matplotlib, Seaborn, Plotly

Web application: Streamlit

Explainability: model interpretation utilities

Version control: Git and GitHub

Project Structure

Customer_Churn/
│
├── data/                       # Training and testing CSVs (pooled and re-split at runtime)
├── models/                     # Saved model and preprocessing artifacts
├── reports/                    # Metrics, charts, and evaluation reports
├── src/
│   ├── batch_predict.py        # Batch prediction workflow
│   ├── config.py               # Central paths and configuration
│   ├── dashboard.py            # Dashboard support functions
│   ├── data_loader.py          # Dataset loading, pooling, and re-splitting
│   ├── eda.py                  # Exploratory data analysis
│   ├── evaluate.py             # Model evaluation
│   ├── explainability.py       # Prediction-explanation utilities
│   ├── llm_summary.py          # Analytical summary generation
│   ├── logger.py               # Application logging
│   ├── predict.py              # Single-customer prediction
│   ├── preprocessing.py        # Cleaning and feature transformation
│   ├── train.py                # Model training, threshold selection, and evaluation
│   └── utils.py                # Shared helper functions
│
├── app.py                      # Streamlit application
├── main.py                     # Complete ML pipeline entry point
├── requirements.txt            # Python dependencies
├── .gitignore                  # Git exclusion rules
└── README.md                   # Project documentation

`models/`, `reports/`, and `output/` are generated by running `main.py`.

Installation

1. Clone the repository

git clone https://github.com/singhdavinderdeosi/Customer_Churn.git
cd Customer_Churn

2. Create a virtual environment

Python 3.11 or 3.12 is recommended.

Windows PowerShell

py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1

Windows Git Bash

py -3.12 -m venv venv
source venv/Scripts/activate

Linux or macOS

python3 -m venv venv
source venv/bin/activate

3. Install dependencies

python -m pip install --upgrade pip
pip install -r requirements.txt

Usage

Train and evaluate the models

Run the complete data-analysis and machine-learning pipeline:

python main.py

This process:

Loads the datasets.

Cleans and preprocesses the data.

Generates exploratory-analysis outputs.

Trains the classification models.

Evaluates and compares model performance.

Saves the best model and preprocessing artifacts.

Generates reports for the dashboard.

Launch the Streamlit application

streamlit run app.py

If the streamlit launcher is not detected, use:

python -m streamlit run app.py

The application will normally open at:

http://localhost:8501

Application Modules

Home

Introduces the project, business problem, dataset, and machine-learning workflow.

Single Prediction

Accepts one customer's details and returns the predicted churn class and risk information.

Batch Prediction

Accepts a CSV file, predicts churn for multiple customers, and produces downloadable results.

Dashboard

Displays customer KPIs, churn distribution, feature patterns, dataset insights, and model-comparison results.

About

Provides project, technology, and developer information.

Machine-Learning Workflow

flowchart TD
    A[Load customer data] --> B[Clean and validate data]
    B --> C[Explore and visualize]
    C --> D[Encode and scale features]
    D --> E[Train classification models]
    E --> F[Evaluate and compare]
    F --> G[Save best model]
    G --> H[Predict in Streamlit]

Preprocessing

The preprocessing pipeline:

Removes duplicate or invalid records.

Handles missing numerical values using suitable statistical values.

Handles missing categorical values using the most frequent category.

Removes non-predictive identifiers from the feature set.

One-hot encodes categorical features such as gender, subscription type, and contract length.

Standardizes numerical features.

Applies the same fitted transformations during training and prediction.

Keeping preprocessing and prediction consistent prevents differences between model-training data and real application inputs.

Evaluation Metrics

Metric

Purpose

Accuracy

Overall proportion of correct predictions

Precision

Reliability of positive churn predictions

Recall

Ability to identify customers who actually churn

F1-score

Balance between precision and recall

ROC-AUC

Ability to distinguish churners from non-churners

Confusion Matrix

Counts of correct and incorrect classifications

For churn analysis, recall and F1-score are especially important because failing to identify an actual churner can mean losing a customer before a retention action is taken.

Generated Artifacts

After training, the application stores generated artifacts in:

models/ for the trained model and fitted preprocessing objects.

reports/ for evaluation metrics, comparison tables, and visualizations.

output/ for generated batch-prediction results.

These generated files allow the Streamlit application to make predictions without retraining the models every time it starts.

Screenshots

Add or replace the images below with the final application screenshots stored in the repository:





Future Improvements

Add prediction-history storage using a relational database.

Add automated model-drift monitoring.

Add experiment tracking and model versioning.

Expose predictions through a REST API.

Containerize the application using Docker.

Add automated testing and GitHub Actions.

Deploy the Streamlit dashboard to a cloud platform.

Troubleshooting

Streamlit launcher points to an old folder

If the project directory was moved and Streamlit reports an old Python path, recreate the virtual environment:

rm -rf venv
py -3.12 -m venv venv
source venv/Scripts/activate
pip install -r requirements.txt
python -m streamlit run app.py

In PowerShell, remove the environment with:

Remove-Item -Recurse -Force venv

Saved model cannot be loaded

Retrain the project using the same environment and package versions:

python main.py

Then restart the Streamlit application.

Author

Davinder Singh 

GitHub: singhdavinderdeosi

LinkedIn: Davinder Singh