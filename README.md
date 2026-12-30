# Equipment Fault Prediction

A beginner machine learning project that predicts whether industrial equipment
is faulty from sensor readings (temperature, pressure, vibration, humidity),
equipment type and location.

## Results
- Best model: Random Forest
- Test set (1,535 unseen machines), faulty class: precision 0.946, recall 0.908, F1 0.927
- Engineered "distance from normal" features were essential for Logistic Regression
  (F1 0.85 vs 0.41 on raw sensors) but matter much less for the Random Forest
- Equipment type and location add almost no predictive signal

## What is in this repository
| File | Description |
|---|---|
| `PredMain.ipynb` | Full notebook: cleaning, features, models, evaluation, experiments |
| `report/Equipment_Fault_Prediction_Summary.pdf` | Written project report |
| `equipment_anomaly_data.csv` | Dataset (source: [https://www.kaggle.com/datasets/dnkumars/industrial-equipment-monitoring-dataset]) |
| `LICENSE-DATA.txt` | Apache License 2.0 text covering the dataset |
| `requirements.txt` | Python libraries needed |

## Data
Dataset: "Industrial Equipment Monitoring Dataset" by dnkumars on Kaggle
https://www.kaggle.com/datasets/dnkumars/industrial-equipment-monitoring-dataset

Licensed under the Apache License 2.0 (see `LICENSE-DATA.txt`). The file
`equipment_anomaly_data.csv` is included here unmodified. The dataset is
tagged as synthetic on Kaggle. The notebook creates its own cleaned copy
(negative vibration values set to 0) when run; that copy is not uploaded.

## How to run it
1. Install the libraries: `pip install -r requirements.txt`
2. Open the notebook: `jupyter lab PredMain.ipynb`
3. Run all cells from top to bottom

## Method in brief
1. Cleaned the data (negative vibration values set to 0)
2. Stratified 80/20 train/test split
3. Built deviation-from-normal features using healthy training machines only
4. Compared Logistic Regression and Random Forest with 5-fold cross-validation
5. Evaluated once on the held-out test set
6. Ran experiments removing features to see what mattered

## Limitations
The dataset is unusually clean and likely synthetic, so scores this high should
not be expected on real equipment data.