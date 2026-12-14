# Insurance Company: Vehicle insurance cross-sell: who to call, and how many

An insurer wants to offer vehicle insurance to its existing health insurance customers by phone. Calling everyone is expensive and most customers are not interested. This project ranks customers by their probability of being interested and decides how many of them it is worth calling.

*Based on a data science case assignment from Folksam (2022), rebuilt from scratch. The dataset is not Folksam customer data.*

**Notebook:** [`folksam_vehicle_insurance_cross_sell.ipynb`](folksam_vehicle_insurance_cross_sell.ipynb)


## Approach
1. **Holdout first.** 4,000 customers kept in a separate file, used once at the very end.
2. **Train / validation / test split** (70 / 15 / 15, stratified). All exploration on train only.
3. **Exploratory analysis** with an interpretation under every chart; outliers and class imbalance handled with explicit, justified rules.
4. **Six approaches compared:** a one-line business rule, logistic regression, Random Forest, XGBoost, LightGBM and CatBoost.
5. **Hyperparameter tuning** with 3-fold cross-validation on train (PR-AUC).
6. **Model and threshold chosen on validation only**, with bootstrap intervals and calibration checks; test and holdout used once each.
7. **Business layer:** cumulative gain, deciles, expected profit with a break-even threshold, sensitivity to call costs, and SHAP explanations.

## Results
| Data | PR-AUC | F1 | Recall | Precision | Customers called |
|---|---|---|---|---|---|
| Validation (choice) | 0.369 | 0.460 | 79.2 % | 32.4 % | 30.0 % |
| Test (once) | 0.368 | 0.458 | 79.1 % | 32.2 % | 30.1 % |
| Holdout (once) | 0.382 | 0.469 | 80.0 % | 33.2 % | 29.6 % |

Final model: **CatBoost** (statistically tied with LightGBM and XGBoost; chosen by a rule fixed in advance). Its probabilities are well calibrated.

## Key findings
- Calling the top 10 % of the ranked list reaches 32 % of all interested customers; the top 30 % reaches 79 %. The bottom half of the list contains almost no interested customers.
- Interest is driven mainly by not already having vehicle insurance and by past vehicle damage; age has a curved effect (middle ages most interested).
- **When calls are cheap**, the model and the simple business rule earn about the same. **As calls become more expensive**, the model's advantage grows: at 600 kr per call the rule loses money while the model remains profitable, because it can shrink the list to the most promising customers.
- Recommendation: call a customer when the predicted probability exceeds *cost of a call / value of a sale*. Costs and margins in the notebook are illustrative assumptions.

## How to run
Open the notebook in Google Colab and run all cells. It asks for two CSV files (the working file and the holdout file). The data is not included in this repository.

**Tools:** Python, pandas, scikit-learn, imbalanced-learn, XGBoost, LightGBM, CatBoost, SHAP, matplotlib, seaborn.
