# Heart Disease Classification

An educational end-to-end machine learning project that predicts the presence of heart disease from 13 clinical features (UCI / Cleveland heart disease data, Kaggle version `johnsmith88/heart-disease-dataset`). The goal was to practise the whole workflow: cleaning data, comparing models fairly, tuning, honest evaluation, and describing the limits of the results.

> **Not a medical tool.** This project is for learning purposes only. A model like this could at most support a doctor, never replace one.

## Key points

- **Duplicates were the biggest problem.** 723 of 1,025 rows were duplicates. Left in the data, they end up in both the training and the test set, so the model is tested on patients it has already seen and the results look far better than they really are. After cleaning, 296 unique, valid patients remain.
- **Recall is the key metric.** In a medical context a false negative (a sick patient classified as healthy) is far more dangerous than a false alarm, so the number of missed cases was treated as the main measure of model quality, alongside accuracy, precision, F1 and ROC AUC.
- **Mean and standard deviation, not mean alone.** With under 300 patients, the standard deviation of a metric (about 5 percentage points for accuracy) is often as large as the gap between two models, so small differences are treated as noise, not as a real ranking.
- **Final model: SVM**, selected with cross-validation only and evaluated once on a held-out test set: **5 false negatives and 8 false positives**.

## Dataset

14 columns, 296 patients after cleaning:

| Column | Description |
|---|---|
| `Age` | Age of the patient |
| `Sex` | Sex of the patient |
| `ChestPainType` | Type of chest pain |
| `RestingBP` | Resting blood pressure |
| `Cholesterol` | Serum cholesterol level |
| `FastingBS` | Fasting blood sugar |
| `RestingECG` | Resting electrocardiographic results |
| `MaxHR` | Maximum heart rate achieved |
| `ExerciseAngina` | Exercise-induced angina |
| `Oldpeak` | ST depression induced by exercise |
| `ST_Slope` | Slope of the peak exercise ST segment |
| `NumMajorVessels` | Number of major vessels |
| `Thal` | Thalassemia-related test result |
| `Target` | Presence of heart disease (0 = no, 1 = yes) |

In the original data `Target = 0` meant heart disease, which is confusing, so the labels were inverted: in this project **1 = heart disease, 0 = no heart disease**. After cleaning there are 160 patients without and 136 with heart disease.

## Technologies

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, joblib, kagglehub, Jupyter Notebook (Google Colab)

## Project workflow

### 1. Data cleaning and exploration

- Loaded the dataset (1,025 rows) and renamed the columns for readability.
- Removed 723 duplicate rows (302 unique rows left).
- Checked for missing values (none) and for impossible values: removed rows with `NumMajorVessels = 4` and `Thal = 0`, which are not valid categories (296 rows left).
- Inverted the target so that 1 = heart disease.
- Exploratory analysis: descriptive statistics, correlation matrix, group means by target, target and age distributions.

### 2. Preprocessing

- Separated features and target.
- Random 70% / 30% split: 207 training and 89 test patients (`random_state=42`).
- `StandardScaler` fitted on the training set only and applied to the test set (no information leaks from the test set).

### 3. Model comparison

Ten algorithms were compared on the training set with **repeated stratified 5-fold cross-validation (5 folds x 10 repeats = 50 test folds)**: Logistic Regression, Random Forest, SVM, Decision Tree, KNN, Gaussian Naive Bayes, Gradient Boosting, AdaBoost, Bagging Classifier and MLP.

Cross-validation results with default parameters (mean over 50 folds; std = standard deviation across folds), sorted by accuracy:

| Model | Accuracy | Accuracy std | Precision | Recall | Recall std | F1-score | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.830 | 0.049 | 0.852 | 0.780 | 0.096 | 0.810 | 0.897 |
| SVM | 0.806 | 0.056 | 0.822 | 0.756 | 0.087 | 0.784 | 0.875 |
| Naive Bayes | 0.806 | 0.056 | 0.828 | 0.748 | 0.099 | 0.781 | 0.884 |
| KNN | 0.801 | 0.059 | 0.813 | 0.751 | 0.094 | 0.778 | 0.849 |
| Random Forest | 0.797 | 0.044 | 0.808 | 0.749 | 0.077 | 0.774 | 0.875 |
| AdaBoost | 0.783 | 0.058 | 0.784 | 0.747 | 0.092 | 0.762 | 0.862 |
| MLP Classifier | 0.772 | 0.050 | 0.766 | 0.743 | 0.084 | 0.752 | 0.854 |
| Gradient Boosting | 0.761 | 0.043 | 0.765 | 0.723 | 0.072 | 0.739 | 0.848 |
| Bagging Classifier | 0.750 | 0.059 | 0.767 | 0.686 | 0.100 | 0.718 | 0.836 |
| Decision Tree | 0.729 | 0.068 | 0.714 | 0.715 | 0.093 | 0.711 | 0.728 |

The standard deviations (about 0.05 for accuracy and 0.09 for recall) are larger than the gaps between most of the top models, so the ranking among the leading models should not be over-interpreted.

### 4. Hyperparameter tuning

Logistic Regression, SVM and Random Forest were tuned with `GridSearchCV` on the training set only (repeated stratified 5-fold CV, 3 repeats), optimised for **recall**. Accuracy, ROC AUC and recall were recorded for every candidate.

Selected model: **SVM**, best parameters: `[TODO: paste the output of cell 28, e.g. {'C': ..., 'gamma': ..., 'kernel': ...}]`

Tuned cross-validation results:

| Model | Default CV recall | Tuned CV recall | Default CV accuracy | Tuned CV accuracy | Tuned CV accuracy std | Tuned CV ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| SVM | 0.756 | **0.797** | 0.806 | 0.802 | 0.056 | 0.881 |
| Logistic Regression | 0.780 | 0.787 | 0.830 | 0.837 | 0.042 | 0.900 |
| Random Forest | 0.737 | 0.762 | 0.787 | 0.812 | 0.042 | 0.892 |

Tuning for recall raised the recall of SVM from 0.756 to 0.797 at a tiny cost in accuracy (0.806 to 0.802), so SVM was selected as the model that finds the most sick patients. The differences between the three models are small compared with the standard deviation of the scores, so this is a reasonable choice rather than a clear win. Logistic Regression is nearly as good in recall, with higher accuracy and ROC AUC.

The final model was chosen on cross-validation results only. The test set was not used for any decision.

### 5. Final evaluation (held-out test set, 89 patients)

| Metric | Value |
|---|---:|
| False negatives (sick patients missed) | 5 |
| False positives (false alarms) | 8 |
| Recall | `[TODO]` |
| Accuracy | `[TODO]` |
| Precision | `[TODO]` |
| ROC AUC | `[TODO]` |

With only 89 test patients, a single patient changes these numbers by a few percentage points, so they should be read as approximate.

## Model export

The saved file contains the model, the fitted scaler and the feature order, because the model was trained on scaled data and cannot be used without the scaler.

```python
import joblib

bundle = joblib.load("heart_disease_classification_model.pkl")

# new_patients: a DataFrame with the same 13 feature columns (raw, unscaled values)
X_new = bundle["scaler"].transform(new_patients[bundle["features"]])
predictions = bundle["model"].predict(X_new)   # 1 = heart disease, 0 = no heart disease
```

## Project structure

```text
Heart-Disease-Classification/
│
├── heart_disease_classification.ipynb     # full analysis and model training
├── heart_disease_classification_model.pkl # saved model + scaler + feature list
└── README.md
```

The dataset is downloaded automatically in the notebook with `kagglehub` (`johnsmith88/heart-disease-dataset`).

## Installation and usage

Clone the repository:

```bash
git clone https://github.com/YOUR-USERNAME/heart-disease-classification.git
```

Install dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib kagglehub jupyter
```

Run Jupyter Notebook:

```bash
jupyter notebook
```

Open the notebook and run the cells from top to bottom to reproduce the analysis. The notebook was written in Google Colab; outside Colab, `kagglehub` may require Kaggle API credentials.

## Limitations

- **Very small dataset.** Only 296 unique patients (89 in the test set) from a single source, so results are fragile and can change noticeably with a different split.
- **Duplicates.** The original file contains many duplicated records. They were removed; leaving them in produces overly optimistic results because the same patients appear in training and test data.
- **Missed cases.** The final model still misses some sick patients (5 false negatives on the test set). The number of missed cases can be reduced, for example by lowering the decision threshold, but at the cost of many more false alarms.
- **Not for clinical use.** The model sees only 13 measurements, whereas a doctor also examines the patient, knows their history and can order further tests. Any real use would require much larger and more diverse data and clinical validation.

## Author

**[Małgorzata Judycka]**

Machine Learning | Data Analysis | Python

## License

This project is available for educational and learning purposes.
