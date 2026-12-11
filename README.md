# Customer Churn Prediction

Predicts which bank customers are likely to churn (close their account), using classification models trained on 10,000 customer records — credit score, age, balance, product count, activity status, and geography.

## Why this matters
Retaining an existing customer is far cheaper than acquiring a new one. This project identifies high-risk customers *before* they leave, so a retention team can act with targeted offers instead of finding out after the fact.

## Live demo
🔗 **[Try the interactive churn predictor →](#)** *(add your Streamlit Cloud link here once deployed)*

Enter a customer's details and get an instant churn risk score, plus a breakdown of which factors drive churn most.

## Approach
- Cleaned and encoded categorical features (Geography, Gender)
- Trained and compared three classification models: Random Forest, Logistic Regression, and SVM
- Evaluated using accuracy, precision/recall, **and ROC-AUC** — accuracy alone is misleading here since churn is imbalanced (most customers don't churn), so a model can score high accuracy while still missing most actual churners

## Results

| Model | Accuracy | ROC-AUC |
|---|---|---|
| **Random Forest** | 0.866 | **0.858** |
| Logistic Regression | 0.811 | 0.779 |
| SVM (linear) | — | 0.676 |

Random Forest was the clear winner on ROC-AUC — meaning it separates churners from non-churners most reliably across all decision thresholds, not just at one arbitrary cutoff. It's the model used in the live app above.

## Key insight
Feature importance from the Random Forest model shows **age, number of products, and account activity** are the strongest churn predictors — customers with only one product and low account activity churn at a noticeably higher rate. This points to a concrete retention lever: proactive cross-selling and re-engagement campaigns for single-product, inactive customers.

## Repo contents
- `Churn_Prediction.ipynb` — full analysis: data cleaning, model training, evaluation, ROC-AUC comparison
- `app.py` — Streamlit app for interactive churn risk scoring
- `train_model.py` — trains and saves the Random Forest model used by the app
- `churn_model.pkl`, `scaler.pkl`, `features.pkl` — saved model artifacts
- `requirements.txt` — dependencies

## Run it locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Tools
Python, pandas, scikit-learn, matplotlib, Streamlit

## Dataset
[Churn Modelling dataset, Kaggle](https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling)


