# Customer Churn Prediction

Predicts which telecom customers are likely to leave (churn) and explains why, using the public **IBM Telco Customer Churn** dataset (7,043 customers, 26.5% churned). Dataset: <https://github.com/IBM/telco-customer-churn-on-icp4d> (`data/Telco-Customer-Churn.csv`).

## What it does
1. Cleans the data (blank `TotalCharges` belong to brand-new customers with tenure 0, so they are set to 0).
2. Splits 80% train / 20% test, stratified, so both parts keep the same churn rate.
3. Compares Logistic Regression, Random Forest and XGBoost with 5-fold cross-validation on the **training part only**.
4. Tests the winner **once** on the untouched test part.
5. Explains the model with SHAP and saves the model (`outputs/churn_model.joblib`), the metrics and the SHAP plot.

## Results (real output of `py src/churn.py`)
| Model | 5-fold CV ROC-AUC (train) |
|---|---|
| Logistic Regression | 0.846 |
| Random Forest | 0.845 |
| XGBoost | 0.847 |

Chosen: XGBoost. On the unseen test set: **ROC-AUC 0.844**, PR-AUC 0.662, recall 0.79 and precision 0.52 at the 0.5 threshold.

**Honest note:** a plain Logistic Regression gets almost the same test ROC-AUC (0.842). On this dataset the model type matters little; the features carry the signal. XGBoost was kept because it won cross-validation and works well with SHAP.

## What drives churn (mean |SHAP|)
Month-to-month contract (0.66), short tenure (0.46), high monthly charges, no online security, fiber-optic internet, no tech support, electronic-check payment. In plain words: new customers on flexible month-to-month plans without support services leave most.

![SHAP summary](outputs/shap_summary.png)

## Run it
```
py -m pip install pandas scikit-learn xgboost shap matplotlib joblib pytest
py src/churn.py        # trains, evaluates, writes outputs/
py -m pytest -q        # 4 tests
```

## Files
- `src/churn.py` - the whole pipeline.
- `tests/test_churn.py` - cleaning, stratified split, probabilities and unseen categories, model beats chance on unseen data.
- `outputs/` - model, `metrics.json`, `shap_summary.png`.

## Limits
- One public dataset, one random split (no time ordering, so it does not show how the model ages).
- Precision at 0.5 is 0.52: about half of the customers flagged would not have left. A real campaign should choose the threshold from the cost of a retention offer.
