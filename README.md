# Predicting Customer Purchase Behavior

Predict whether a customer has a purchase history (`Purchase_History`) using customer-related attributes.

## Main assignment

[Predicting_Customer_Purchase_Behavior_ML_assignment_Ravisagar_J.ipynb](Predicting_Customer_Purchase_Behavior_ML_assignment_Ravisagar_J.ipynb) covers exploratory analysis, data cleaning, model comparison, feature importance, model export and business recommendations. Saved charts are included. Run the cells locally to regenerate tables.

## Two-model baseline

Can retail customer attributes distinguish customers with a recorded purchase from those without one? This project classifies `Purchase_History`. The dataset has no time-based holdout, so these results do not establish future purchase behavior.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Run in VS Code

1. Open this folder and select a Python environment with the Python and Jupyter extensions installed.
2. Run `python -m pip install -r requirements.txt` in the terminal.
3. Place an authorized copy of `Retail_Customer_Insights.csv` in this folder.
4. Open the main assignment linked above or **Predicting Customer Purchase Behavior.ipynb** for the baseline, select the same kernel and choose **Run All**. To train directly, run `python customer_purchase_prediction.py`.

The script writes aggregate metrics to `purchase_prediction_results.json` and test records with both predictions to `purchase_predictions.csv`. Keep customer-level data private unless cleared for distribution.

## Method

The script excludes Customer_ID, treats sentinel values and invalid ages, incomes and expenditures as missing, then uses a stratified 80/20 split with seed 42. Each pipeline imputes and scales numeric features and fills and one-hot encodes categorical features using training data. Both classifiers use balanced class weights.

## Baseline results on 20,000 test records

| Model | Accuracy | ROC AUC |
| --- | ---: | ---: |
| Logistic regression | 50.16% | 0.5012 |
| Random forest | 50.84% | 0.4968 |

Always choosing the majority class would correctly classify 11,994 of 20,000 records (59.97%). Neither model beats that baseline. Both ROC AUC values are close to chance. Before using these predictions for targeting, verify how the label was generated and evaluate features available before the purchase date.


## Author
Ravisagar Joshi

-------------------