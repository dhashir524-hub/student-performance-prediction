# Student Performance Prediction

## Project Overview
This project uses Machine Learning to predict students' final mathematics grades based on student-related information.

The goal is to explore student data, prepare features, train regression models, evaluate their performance, and visualize the results.

## Dataset
- Source: UCI Student Performance Dataset
- Students: 395
- Features: 32 input features
- Target: G3 (final mathematics grade)

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Joblib

## Machine Learning Models
1. Linear Regression
2. Decision Tree Regression
3. Random Forest Regression
4. Tuned Random Forest Regression

## Best Model Results

Selected Model: Tuned Random Forest (max_depth=5)

| Metric | Result |
|---|---:|
| MAE | 1.1615 |
| MSE | 3.7903 |
| R² Score | 0.8152 |

## Visualizations
Four visualizations were created:
1. Actual vs Predicted Grades
2. Model Performance Comparison
3. Feature Importance
4. Prediction Error Distribution

## Project Structure

```text
Student-Performance-Prediction/
├── dataset/
│   └── student-mat.csv
├── graphs/
│   ├── actual_vs_predicted.png
│   ├── model_performance_comparison.png
│   ├── feature_importance.png
│   └── prediction_error_distribution.png
├── models/
│   └── best_student_model.pkl
├── main.py
└── README.md
```

## Installation

Install the required libraries:

```bash
py -m pip install numpy pandas matplotlib scikit-learn joblib
```

## Run the Project

```bash
py main.py
```

## Learning Outcomes
- Data exploration and analysis
- Data cleaning and preprocessing
- One-hot encoding
- Training and testing Machine Learning models
- Model evaluation and comparison
- Overfitting analysis
- Feature importance
- Data visualization
- Saving and loading trained models

## Author
AI/ML Learning Project — Student Performance Prediction
## Dataset Attribution

Cortez, P. (2008). Student Performance.
UCI Machine Learning Repository.
https://doi.org/10.24432/C5TG7T

License: Creative Commons Attribution 4.0 (CC BY 4.0).