print("welcome to the student performance prediction1")

student_name="ali"
marks=86

print("student:",student_name)
print("marks:",marks)


import pandas as pd



# Load the student dataset
df = pd.read_csv("dataset/student-mat.csv", sep=";")

# Display the first 5 rows
print("Dataset Shape:", df.shape)
# Display all column names
print("\nDataset Columns:")
print(df.columns)
print(df.head())
# Check dataset information
print("\nDataset Information:")
df.info()
# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())
# Calculate average final grade
average_marks = df["G3"].mean()

print("\nAverage Final Grade:", average_marks)
# Find highest and lowest final grades
highest_grade = df["G3"].max()
lowest_grade = df["G3"].min()

print("Highest Final Grade:", highest_grade)
print("Lowest Final Grade:", lowest_grade)
# Calculate median final grade
median_grade = df["G3"].median()

print("Median Final Grade:", median_grade)
#calculate mode final garde
mode_grade=df["G3"].mode()
print("mode final grade;",mode_grade)
#calculate standard deviation of final grade
std_grade=df["G3"].std()
print("standard deviation of final grade:",std_grade)
# average final grade according to study time
studytime_grades = df.groupby("studytime")["G3"].mean()

print("\nAverage Grade by Study Time:")
print(studytime_grades)

import matplotlib.pyplot as plt
#create a bar chart
studytime_grades.plot(kind="bar")
plt.title("study time vs final grades")
plt.xlabel("study time category")
plt.ylabel("average final grade")

plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("graphs/studytime_vs_grades.png")
plt.show()
# Check duplicate records
duplicate_count = df.duplicated().sum()

print("\nDuplicate Records:", duplicate_count)
# Check duplicate records
duplicate_count = df.duplicated().sum()

print("\nDuplicate Records:", duplicate_count)
# Identify numerical and categorical columns
numerical_columns = df.select_dtypes(include=["int64", "float64"]).columns
categorical_columns = df.select_dtypes(include=["object", "str"]).columns

print("\nNumerical Columns:")
print(numerical_columns)

print("\nCategorical Columns:")
print(categorical_columns)
# Separate features and target

X = df.drop("G3", axis=1)
y = df["G3"]

print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)
# Encode categorical columns
X = pd.get_dummies(X, drop_first=True)

print("\nFeatures After Encoding:", X.shape)
# Split dataset into training and testing sets

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining Features:", X_train.shape)
print("Testing Features:", X_test.shape)

print("Training Target:", y_train.shape)
print("Testing Target:", y_test.shape)

# Day 4: Machine Learning Model Training

from sklearn.linear_model import LinearRegression

print("\nLinear Regression imported successfully!")

# Create Linear Regression model

model = LinearRegression()

print("\nMachine Learning Model Created Successfully!")

# Train the Linear Regression model

model.fit(X_train, y_train)

print("\nModel Trained Successfully!")

 # Make predictions using testing data

y_pred = model.predict(X_test)

print("\nFirst 10 Predicted Grades:")
print(y_pred[:10])

print("\nFirst 10 Actual Grades:")
print(y_test[:10].values)

# Evaluate Model Performance

from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
mae= mean_absolute_error(y_test,y_pred)
mse= mean_squared_error(y_test,y_pred)
r2=r2_score(y_test,y_pred)

print("\nModel Evaluation:")
print("Mean Absolute Error:", mae)
print("Mean Squared Error:", mse)
print("R2 Score:", r2)

# Compare with a baseline model

from sklearn.dummy import DummyRegressor

baseline_model = DummyRegressor(strategy="mean")

baseline_model.fit(X_train, y_train)

baseline_predictions = baseline_model.predict(X_test)

baseline_mae = mean_absolute_error(y_test, baseline_predictions)
baseline_r2 = r2_score(y_test, baseline_predictions)

print("\nBaseline Model Evaluation:")
print("Baseline MAE:", baseline_mae)
print("Baseline R2 Score:", baseline_r2)

# Examine Linear Regression coefficients

feature_importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Coefficient": model.coef_
})

feature_importance["Absolute Coefficient"] = (
    feature_importance["Coefficient"].abs()
)

feature_importance = feature_importance.sort_values(
    by="Absolute Coefficient",
    ascending=False
)

print("\nTop 10 Features by Absolute Coefficient:")
print(feature_importance.head(10))

# Visualize top 10 feature coefficients

top_features = feature_importance.head(10)

top_features.sort_values(
    by="Coefficient"
).plot(
    x="Feature",
    y="Coefficient",
    kind="barh",
    legend=False
)

plt.title("Top 10 Linear Regression Coefficients")
plt.xlabel("Coefficient")
plt.ylabel("Feature")
plt.tight_layout()

plt.savefig("graphs/top_10_features.png")
plt.show()

# Day 5: Decision Tree Regression

from sklearn.tree import DecisionTreeRegressor

# Create Decision Tree model
tree_model = DecisionTreeRegressor(random_state=42)

# Train the model
tree_model.fit(X_train, y_train)

# Make predictions
tree_predictions = tree_model.predict(X_test)

# Evaluate the model
tree_mae = mean_absolute_error(y_test, tree_predictions)
tree_mse = mean_squared_error(y_test, tree_predictions)
tree_r2 = r2_score(y_test, tree_predictions)

print("\nDecision Tree Model Evaluation:")
print("MAE:", tree_mae)
print("MSE:", tree_mse)
print("R2 Score:", tree_r2)

# Day 5: Random Forest Regression

from sklearn.ensemble import RandomForestRegressor

# Create Random Forest model
forest_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# Train the model
forest_model.fit(X_train, y_train)

# Make predictions
forest_predictions = forest_model.predict(X_test)

# Evaluate the model
forest_mae = mean_absolute_error(y_test, forest_predictions)
forest_mse = mean_squared_error(y_test, forest_predictions)
forest_r2 = r2_score(y_test, forest_predictions)

print("\nRandom Forest Model Evaluation:")
print("MAE:", forest_mae)
print("MSE:", forest_mse)
print("R2 Score:", forest_r2)

# Check training and testing performance

print("\nRandom Forest Performance Comparison:")

train_score = forest_model.score(X_train, y_train)
test_score = forest_model.score(X_test, y_test)

print("Training R2 Score:", train_score)
print("Testing R2 Score:", test_score)

# Random Forest with limited tree depth

tuned_forest = RandomForestRegressor(
    n_estimators=100,
    max_depth=5,
    random_state=42
)

tuned_forest.fit(X_train, y_train)

tuned_train_score = tuned_forest.score(X_train, y_train)
tuned_test_score = tuned_forest.score(X_test, y_test)

print("\nTuned Random Forest Performance:")
print("Training R2 Score:", tuned_train_score)
print("Testing R2 Score:", tuned_test_score)
# Evaluate tuned Random Forest

tuned_predictions = tuned_forest.predict(X_test)

tuned_mae = mean_absolute_error(y_test, tuned_predictions)
tuned_mse = mean_squared_error(y_test, tuned_predictions)
tuned_r2 = r2_score(y_test, tuned_predictions)

print("\nTuned Random Forest Evaluation:")
print("MAE:", tuned_mae)
print("MSE:", tuned_mse)
print("R2 Score:", tuned_r2)
# Save the best model

import joblib

joblib.dump(tuned_forest, "models/best_student_model.pkl")

print("\nBest model saved successfully!")

# Save the best model

import joblib

joblib.dump(tuned_forest, "models/best_student_model.pkl")

print("\nBest model saved successfully!")
# Load the saved model

loaded_model = joblib.load("models/best_student_model.pkl")

print("\nSaved model loaded successfully!")

# Make predictions using the loaded model

test_predictions = loaded_model.predict(X_test)

print("First 5 predictions:", test_predictions[:5])

# Day 6 - Actual vs Predicted Grades
import matplotlib.pyplot as plt
plt.figure(figsize=(8, 6))
plt.scatter(y_test,test_predictions, alpha=0.7)

plt.plot(
    [0,20],
    [0,20],
    color="red",
    linestyle="--",
    label="perfect prediction"

)
plt.xlabel("actual grades")
plt.ylabel("predicted grades")
plt.title ("actual vs predicted grades")

plt.legend()
plt.grid(True)

plt.savefig("graphs/actual_vs_predicted.png")
plt.show()

# Day 6 - Model Performance Comparison

models = [
    "Linear Regression",
    "Decision Tree",
    "Random Forest",
    "Tuned Random Forest"
]

r2_scores = [
    r2,
    tree_r2,
    forest_r2,
    tuned_r2
]

plt.figure(figsize=(10, 6))

plt.bar(models, r2_scores)

plt.xlabel("Machine Learning Models")
plt.ylabel("R2 Score")
plt.title("Model Performance Comparison")

plt.xticks(rotation=20)
plt.ylim(0, 1)
plt.grid(axis="y")

plt.savefig("graphs/model_performance_comparison.png")

plt.show()
# Day 6 - Feature Importance

feature_importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": tuned_forest.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

top_features = feature_importance.head(10)

plt.figure(figsize=(10, 6))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.title("Top 10 Important Features")

plt.gca().invert_yaxis()

plt.grid(axis="x")

plt.savefig("graphs/feature_importance.png")

plt.show()

print("\nTop 10 Important Features:")
print(top_features)
# Day 6 - Prediction Error Distribution

prediction_errors = y_test - tuned_predictions

plt.figure(figsize=(8, 6))

plt.hist(prediction_errors, bins=15, edgecolor="black")

plt.axvline(
    x=0,
    color="red",
    linestyle="--",
    label="Zero Error"
)

plt.xlabel("Prediction Error")
plt.ylabel("Number of Students")
plt.title("Distribution of Prediction Errors")

plt.legend()
plt.grid(axis="y")

plt.savefig("graphs/prediction_error_distribution.png")

plt.show()

print("\nAverage Prediction Error:", prediction_errors.mean())



