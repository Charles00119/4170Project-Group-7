# Predicting Customer Churn in Telecommunications

CSI 4170 Machine Learning, Group 7

Charles Wehbe, Jingpei Zhong, Shubham Jha

## About the project

This project predicts whether a telecom customer will leave the company (churn).
We compared four models and three ways of handling class imbalance, which gives
12 combinations in total.

- Models: Logistic Regression, Decision Tree, Random Forest, XGBoost
- Imbalance methods: no adjustment, class weights, SMOTE-NC

## Dataset

IBM Telco Customer Churn dataset. It has 7,043 customers and 21 columns.
About 26.5% of the customers churned.

Source: https://github.com/IBM/telco-customer-churn-on-icp4d

## Files

- `Phase2Code.py` - the code that cleans the data, trains the models and makes the results
- `WA_Fn-UseC_-Telco-Customer-Churn.csv` - the dataset
- `results.csv` - the scores for all 12 combinations
- `f1_comparison.png` - F1 score for each model and imbalance method
- `confusion_matrix.png` - confusion matrix of the best model
- `feature_importance.png` - feature importance of the best model
- `churn_model.joblib` - the saved best model

## How to run

Install the libraries:

```
python -m pip install pandas matplotlib scikit-learn imbalanced-learn xgboost joblib
```

Then run:

```
python Phase2Code.py
```

It takes a few minutes and creates the results file, the three charts and the saved model.

## Results

The best model was Random Forest with class weights.

| Metric | Score |
| --- | --- |
| F1 | 0.636 |
| Recall | 0.794 |
| Precision | 0.530 |
| ROC-AUC | 0.844 |

Handling the class imbalance made a bigger difference than the choice of model.
The most important features were a month-to-month contract and tenure.