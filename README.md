# Car Insurance Claim Prediction

A Streamlit web application that predicts whether a driver will file an insurance claim. Five models are trained and compared: Naive Bayes, Decision Tree, Random Forest, XGBoost and SVM.

Machine Learning (10672311), An-Najah National University, Fall 2026.

**Live application:** to be added

## How to run

Python 3.12 is needed.

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The trained models are already in the `models` folder. To train them again:

```bash
python scripts/train_all.py
```

## Dataset

[Car Insurance Data](https://www.kaggle.com/datasets/sagnik1511/car-insurance-data) on Kaggle: 10,000 drivers, 19 columns. The target is `OUTCOME` (1 = claim, 0 = no claim).

## Results

| Model | CV Accuracy | CV F1 | Test Accuracy | Test Precision | Test Recall | Test F1 | Test AUC |
|---|---|---|---|---|---|---|---|
| Naive Bayes | 0.792 ± 0.012 | 0.705 ± 0.012 | 0.784 | 0.624 | 0.779 | 0.693 | 0.868 |
| Decision Tree | 0.850 ± 0.004 | 0.761 ± 0.010 | 0.844 | 0.735 | 0.785 | 0.759 | 0.906 |
| Random Forest | 0.854 ± 0.006 | 0.766 ± 0.008 | 0.844 | 0.745 | 0.763 | 0.754 | 0.910 |
| **XGBoost** | **0.857 ± 0.007** | **0.769 ± 0.009** | **0.848** | **0.760** | **0.754** | **0.757** | **0.916** |
| SVM | 0.853 ± 0.006 | 0.762 ± 0.007 | 0.848 | 0.759 | 0.752 | 0.756 | 0.912 |

XGBoost is the best model: it has the highest cross-validation F1 and the highest test ROC-AUC.

## Project structure

```
app.py               the Streamlit application
views/               one file per page
ui/                  charts and shared code of the pages
claims_ml/           data, preprocessing, models, training, evaluation, saving
scripts/train_all.py trains and saves the five models
models/              the saved models (joblib)
notebooks/           the full analysis
data/raw/            the dataset
docs/                report, presentation and screenshots
```
