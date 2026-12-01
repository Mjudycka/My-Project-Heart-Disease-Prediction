# Heart Disease Classification

## About the Project

This project focuses on predicting heart disease using machine learning classification algorithms. The main objective is to analyze patient health data, compare different classification models, and identify the algorithm that provides the best predictive performance.

The project includes Exploratory Data Analysis (EDA), data preprocessing, model training, performance evaluation, and hyperparameter tuning.

The dataset contains 1,025 patient records and 13 features related to cardiovascular health.

## Dataset

The dataset consists of 14 columns:

- `Age` – Age of the patient
- `Sex` – Sex of the patient
- `ChestPainType` – Type of chest pain
- `RestingBP` – Resting blood pressure
- `Cholesterol` – Serum cholesterol level
- `FastingBS` – Fasting blood sugar
- `RestingECG` – Resting electrocardiographic results
- `MaxHR` – Maximum heart rate achieved
- `ExerciseAngina` – Exercise-induced angina
- `Oldpeak` – ST depression induced by exercise
- `ST_Slope` – Slope of the peak exercise ST segment
- `NumMajorVessels` – Number of major vessels
- `Thal` – Thalassemia-related test result
- `Target` – Presence of heart disease (0 = No, 1 = Yes)

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Jupyter Notebook

## Project Workflow

### 1. Data Exploration

- Loaded and inspected the dataset.
- Renamed columns for better readability.
- Checked for missing values.
- Generated descriptive statistics.
- Analyzed feature correlations.
- Visualized target and age distributions.

### 2. Data Preprocessing

- Separated features and target variable.
- Split the dataset into training (70%) and testing (30%) sets.
- Applied StandardScaler for feature scaling.

### 3. Model Training and Comparison

Implemented and compared ten machine learning algorithms:

- Logistic Regression
- Random Forest
- Support Vector Machine (SVM)
- Decision Tree
- K-Nearest Neighbors (KNN)
- Gaussian Naive Bayes
- Gradient Boosting
- AdaBoost
- Bagging Classifier
- Multi-Layer Perceptron (MLP)

Models were evaluated using 5-fold cross-validation.

### 4. Model Evaluation

The following metrics were used:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Execution time

### 5. Hyperparameter Tuning

Random Forest was selected for further optimization using GridSearchCV.

Best parameters:

- `n_estimators`: 100
- `max_depth`: 20
- `min_samples_split`: 2

Best cross-validation accuracy: **96.51%**

## Results

### Model Comparison

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Decision Tree | 97.07% | 95.97% | 98.67% | 97.28% | 96.98% |
| MLP Classifier | 96.65% | 95.94% | 97.88% | 96.88% | 97.29% |
| Random Forest | 96.51% | 96.11% | 97.35% | 96.72% | 99.33% |
| Bagging Classifier | 95.40% | 95.10% | 96.28% | 95.66% | 98.28% |
| Gradient Boosting | 94.14% | 92.75% | 96.54% | 94.57% | 98.07% |
| AdaBoost | 91.35% | 91.09% | 92.84% | 91.91% | 95.49% |
| SVM | 90.80% | 89.82% | 93.09% | 91.41% | 95.99% |
| KNN | 84.93% | 84.16% | 88.05% | 85.96% | 93.28% |
| Logistic Regression | 84.80% | 82.34% | 90.72% | 86.30% | 91.89% |
| Naive Bayes | 83.96% | 83.25% | 87.00% | 85.08% | 90.82% |

### Final Model Performance

After hyperparameter tuning, the Random Forest model achieved:

- **Test Accuracy:** 98.05%
- **Correct Predictions:** 302 out of 308
- **Best Cross-Validation Accuracy:** 96.51%

Random Forest achieved the highest ROC-AUC score among the initially evaluated models, making it a strong candidate for further optimization.

## Model Export

The optimized Random Forest model was saved using Joblib.

```python
import joblib

joblib.dump(best_rf, 'heart_disease_classification_model.pkl')
```

The saved model can be loaded using:

```python
model = joblib.load('heart_disease_classification_model.pkl')
```

## Project Structure

```text
Heart-Disease-Classification/
│
├── heart.csv
├── heart_disease_classification.ipynb
├── heart_disease_classification_model.pkl
└── README.md
```

## Installation and Usage

Clone the repository:

```bash
git clone https://github.com/YOUR-USERNAME/heart-disease-classification.git
```

Install dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter
```

Run Jupyter Notebook:

```bash
jupyter notebook
```

Open the notebook and execute the cells to reproduce the analysis and model training process.

## Limitations

This project is intended for educational and research purposes only. The model is not designed for clinical use or medical diagnosis.

The dataset may contain duplicate observations, which can affect model evaluation and lead to overly optimistic performance estimates. Further validation on independent datasets is necessary.

## Author

**Marek**

Machine Learning | Data Analysis | Python

## License

This project is available for educational and learning purposes.
