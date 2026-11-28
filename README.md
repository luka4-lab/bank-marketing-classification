# bank-marketing-classification
Predicting which bank clients will subscribe to a term deposit using a tuned random forest on imbalanced data, with leakage-free pipelines, threshold tuning, and a ranked "who to call first" view.
# Bank Marketing: Term Deposit Subscription Prediction

## Goal
Predict which bank clients are likely to subscribe to a term deposit, so the bank can
call the most promising clients first instead of calling at random.

## Data
UCI Bank Marketing dataset (Moro, Rita & Cortez, 2014). This project uses `bank.csv`,
the 10% sample: 4,521 clients, 16 input features, and a yes/no target.
Only about **11.5%** of clients subscribed, so the data is imbalanced.

## Approach
1. **Class balance check:** an "always say no" model is already 88.5% accurate, so accuracy
   is not used to judge models.
2. **Leakage removed:** the `duration` column (call length) is only known after the client
   has answered, so it is dropped.
3. **Stratified 80/20 train/test split** to keep the same share of subscribers in both.
4. **Preprocessing pipeline:** numeric features are scaled, categorical features are
   one-hot encoded. All steps are fitted on training data only.
5. **Model comparison** with 5-fold stratified cross-validation on recall, precision, F1,
   PR-AUC and ROC-AUC: logistic regression, random forest, and gradient boosting.
6. **Tuning:** `RandomizedSearchCV` on the best model, scored by PR-AUC.
7. **Threshold tuning:** the decision threshold (0.237) was chosen from out-of-fold
   training predictions using F2, which favours recall. The test set was not used for this.
8. **Final evaluation** on the held-out test set, used once.

## Results (test set)
| Metric | Value |
|---|---|
| PR-AUC | 0.358 (baseline = 0.115) |
| ROC-AUC | 0.747 |
| Recall (subscribers) | 0.712 |
| Precision (subscribers) | 0.195 |

**Business view:** calling only the top 10% of clients ranked by the model reaches
**36%** of all subscribers (random calling reaches about 10%). The top 20% reaches 52%.

## Model comparison (cross-validation)
| Model | PR-AUC |
|---|---|
| Logistic regression (balanced) | 0.351 |
| Random forest (balanced) | 0.373 |
| Gradient boosting + oversampling | 0.346 |

## Limitations
- Small dataset: only 104 subscribers in the test set, so results are noisy.
- Precision is modest: most flagged clients still decline.
- Next steps: train on the full 45,211-row file, try XGBoost or LightGBM, and calibrate
  the predicted probabilities.

## How to run
Open the notebook in Google Colab, upload `bank.csv`, and run all cells in order.

## Tools
Python, pandas, scikit-learn, imbalanced-learn, matplotlib, seaborn
