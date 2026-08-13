# Credit Card Fraud Detection

End-to-end fraud detection on the real Kaggle credit-card dataset (284,807 transactions, 0.17% fraud). Covers the full workflow a data scientist does on the job: EDA, imbalanced-data handling, model comparison, correct metrics, and explainability.

Gerçek Kaggle kredi kartı verisi (284.807 işlem, %0.17 fraud) üzerinde uçtan uca fraud tespiti. Bir veri bilimcisinin iş başında yaptığı tüm akışı kapsar: EDA, dengesiz veri yönetimi, model karşılaştırması, doğru metrikler ve açıklanabilirlik.

## What's inside · İçerik

- **EDA** — class imbalance, amount distributions, correlation on a balanced subsample
- **Preprocessing** — RobustScaler on `Amount`/`Time`, stratified split (test keeps the real 0.17% fraud rate)
- **Imbalance handling** — class weights & SMOTE, applied to training only (no leakage)
- **Models** — Logistic Regression vs XGBoost vs SMOTE+LogReg
- **Metrics** — PR-AUC, ROC-AUC, precision/recall (not accuracy)
- **Explainability** — SHAP feature attributions
- **Threshold tuning** — set the decision threshold to a business recall target

## Results · Sonuçlar

| Model | PR-AUC | ROC-AUC | Precision | Recall |
|-------|:------:|:-------:|:---------:|:------:|
| **XGBoost** (scale_pos_weight) | **0.853** | **0.986** | 0.626 | 0.837 |
| SMOTE + Logistic Regression | 0.724 | 0.971 | 0.059 | 0.918 |
| Logistic Regression (weighted) | 0.719 | 0.972 | 0.061 | 0.918 |

XGBoost is the strongest model. Lowering its threshold to 0.385 reaches 85.7% recall at 0.55 precision — the precision/recall trade-off a fraud team decides based on the cost of a missed fraud vs a false alarm.

XGBoost en güçlü model. Eşiği 0.385'e düşürünce %85.7 recall'a (precision 0.55) ulaşılıyor — bir fraud ekibinin, kaçan fraud mı yoksa yanlış alarm mı daha maliyetli kararına göre belirlediği denge.

## Run · Çalıştırma

Open `fraud_detection_colab.ipynb` in Google Colab, upload `creditcard.csv`, and run the cells top to bottom.
`fraud_detection_colab.ipynb`'yi Google Colab'da aç, `creditcard.csv`'yi yükle ve hücreleri yukarıdan aşağı çalıştır.

**Data · Veri:** [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (not committed to the repo · repoya eklenmedi)

## Tech stack

`Python` · `pandas` · `scikit-learn` · `XGBoost` · `imbalanced-learn (SMOTE)` · `SHAP` · `matplotlib` / `seaborn`