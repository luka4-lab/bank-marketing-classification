# Bank Marketing: Term Deposit Subscription Prediction

Predicting which bank clients will subscribe to a term deposit, using a tuned random forest on
imbalanced data, with leakage-free pipelines, threshold tuning, and a ranked "who to call first" view.

## Goal
Predict which clients are likely to subscribe, so the bank can call the most promising ones
first instead of calling at random.

## Data
[UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing)
(Moro, Rita & Cortez, 2014). This project uses `bank.csv`, the 10% sample: 4,521 clients,
16 input features and a yes/no target (15 features after dropping `duration`).
Only about **11.5%** of clients subscribed, so the data is imbalanced.
The data file is not included in this repository.

## How to run
1. Download `bank.zip` from the UCI link above and extract `bank.csv`.
2. Open the notebook in Google Colab and upload `bank.csv` when asked.
3. Run all cells in order (Runtime -> Run all).

## Approach
1. **Class balance check:** an "always say no" model is already 88.5% accurate, so accuracy
   is not used to judge models.
2. **Leakage removed:** the `duration` column (call length) is only known after the client
   has answered, so it is dropped.
3. **Stratified 80/20 train/test split**, keeping the same share of subscribers in both.
4. **Preprocessing pipeline:** numeric features scaled, categorical features one-hot encoded,
   all fitted on training data only.
5. **Model comparison** with 5-fold stratified cross-validation on recall, precision, F1,
   PR-AUC and ROC-AUC.
6. **Tuning:** `RandomizedSearchCV` on the best model, scored by PR-AUC.
7. **Threshold tuning:** threshold 0.237, chosen from out-of-fold training predictions using
   F2 (favours recall). The test set was not used for this.
8. **Final evaluation** on the held-out test set, used once.

## Results

**Model comparison (cross-validation)**

| Model | PR-AUC |
|---|---|
| Logistic regression (balanced) | 0.351 |
| Random forest (balanced) | 0.373 |
| Gradient boosting + oversampling | 0.346 |

**Final model (test set)**

| Metric | Value |
|---|---|
| PR-AUC | 0.358 (baseline = 0.115) |
| ROC-AUC | 0.747 |
| Recall (subscribers) | 0.712 |
| Precision (subscribers) | 0.195 |

**Business view:** calling only the top 10% of clients ranked by the model reaches **36%** of
all subscribers (random calling reaches about 10%). The top 20% reaches 52%.

## Conclusion
The model ranks clients about three times better than chance (PR-AUC 0.358 vs 0.115). At the
tuned threshold it catches 71% of subscribers, but only about 1 in 5 flagged clients actually
subscribes, so it is best used to prioritise calls rather than to predict individuals.

## Limitations
- Small dataset: only 104 subscribers in the test set, so results are noisy.
- Precision is modest, and the threshold favours recall. If calls are expensive, call only
  the top 10-20% or raise the threshold.
- Next steps: train on the full 45,211-row file, try XGBoost or LightGBM, and calibrate the
  predicted probabilities.

## Tools
Python, pandas, scikit-learn, imbalanced-learn, matplotlib, seaborn
