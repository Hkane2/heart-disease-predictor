# ❤️ Heart Disease Risk Predictor

A Streamlit web app that estimates a patient's probability of heart disease from 11 clinical measurements, using a scikit-learn Logistic Regression pipeline.

**Test accuracy: 89.7% · F1: 0.91** (stratified 80/20 split, 918 patients)

## How it works

All preprocessing lives in a single scikit-learn `Pipeline`, so the app and the training script use exactly the same steps:

| Step | Columns | What it does |
|---|---|---|
| Zero-as-missing imputation + scaling | `RestingBP`, `Cholesterol` | A value of 0 is physiologically impossible, so it's treated as missing and replaced with the training mean |
| Standard scaling | `Age`, `MaxHR`, `Oldpeak` | Puts numeric features on the same scale |
| Passthrough | `FastingBS` | Already binary |
| One-hot encoding | `Sex`, `ChestPainType`, `RestingECG`, `ExerciseAngina`, `ST_Slope` | Categorical → indicator columns |
| Classifier | — | `LogisticRegression(max_iter=1000)` |

## Run it locally

```bash
git clone https://github.com/Hkane2/heart-disease-predictor.git
cd heart-disease-predictor
pip install -r requirements.txt
streamlit run app.py
```

To see the evaluation metrics and full classification report:

```bash
python train_model.py
```

## Project structure

```
├── app.py            # Streamlit UI – collects inputs, shows risk probability
├── train_model.py    # Preprocessing pipeline, training and evaluation
├── heart.csv         # Dataset (918 patients, 11 features + target)
└── requirements.txt
```

## Dataset

[Heart Failure Prediction dataset](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction) (918 observations combined from five UCI heart disease datasets).

## Disclaimer

This is an educational machine-learning project, not a medical tool. It does not provide a diagnosis — consult a doctor for any health concerns.
