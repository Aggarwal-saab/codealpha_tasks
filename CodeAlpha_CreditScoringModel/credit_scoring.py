
from ucimlrepo import fetch_ucirepo
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Download dataset
german_credit = fetch_ucirepo(id=144)

# Extract features and target
X = german_credit.data.features
y = german_credit.data.targets

# Combine into one DataFrame
df = X.copy()
df["credit_risk"] = y.iloc[:, 0]

X = df.drop("credit_risk", axis=1)
y = df["credit_risk"]

print("Dataset loaded successfully!")

#-------------------------------------------------------------------------------------------------------------------------------------------------------------------

# Data exploration (EDA)

#-------------------------------------------------------------------------------------------------------------------------------------------------------------------

#==========================================================
# Identify numerical and categorical features
#==========================================================

# Identify numerical columns
numerical_columns = df.select_dtypes(
    include=["number"]
).columns

print("Numerical Features:")
print(numerical_columns.tolist())


# Identify categorical columns
categorical_columns = df.select_dtypes(
    include=["object","str","category"]
).columns

print("\nCategorical Features:")
print(categorical_columns.tolist())


#==========================================================
# Analyze credit risk distribution
#==========================================================

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="credit_risk"
)

plt.title("Credit Risk Distribution")
plt.xlabel("Credit Risk")
plt.ylabel("Number of Applicants")

plt.show()


# ==========================================================
# Analyze numerical features
# ==========================================================

# # Let's create histograms to understand the distribution of numerical data.
# # this code run and see histogram of numercal columns of data 

# df[numerical_columns].hist(
#     figsize=(15, 12),
#     bins=20
# )

# plt.suptitle("Distribution of Numerical Features")

# plt.tight_layout()
# plt.show()


# ==========================================================
# Analyze categorical features
# ==========================================================


# for column in categorical_columns:

#     print("\nColumn:", column)

#     print(df[column].value_counts().head(10))


#==========================================================
# Understand relationships between numerical features
#==========================================================


correlation = df[numerical_columns].corr()

plt.figure(figsize=(12, 8))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")

plt.show()

#-------------------------------------------------------------------------------------------------------------------------------------------------------------------

# Data preprocessing and feature engineering

#-------------------------------------------------------------------------------------------------------------------------------------------------------------------


#==========================================================
# Separate features and target
#==========================================================


X = df.drop("credit_risk", axis=1)

Y = df["credit_risk"]

print("Features shape:", X.shape)
print("Target shape:", Y.shape)


#==========================================================
# Split training and testing data
#==========================================================


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)


#==========================================================
# Build a preprocessing pipeline
#==========================================================

numerical_features = X.select_dtypes(
    include=["number"]
).columns

categorical_features = X.select_dtypes(
    include=["object", "str", "category", "bool"]
).columns

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])


#---------------------------------------------------------------------------------------------------------------------

#  Model Building 

#---------------------------------------------------------------------------------------------------------------------



#=======================================================
# Create the three model 
#=======================================================

# Logistic Regression
logistic_model = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])


# Decision Tree
decision_tree_model = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", DecisionTreeClassifier(random_state=42))
])


# Random Forest
random_forest_model = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

#=======================================================
# Train all three models
#=======================================================

# Train Logistic Regression
logistic_model.fit(X_train, y_train)

# Train Decision Tree
decision_tree_model.fit(X_train, y_train)

# Train Random Forest
random_forest_model.fit(X_train, y_train)

print("All three models have been trained successfully!")

#=======================================================
# Make predictions
#=======================================================

# Logistic Regression predictions
lr_predictions = logistic_model.predict(X_test)

# Decision Tree predictions
dt_predictions = decision_tree_model.predict(X_test)

# Random Forest predictions
rf_predictions = random_forest_model.predict(X_test)

print("Logistic Regression Predictions:")
print(lr_predictions[:10])

print("\nDecision Tree Predictions:")
print(dt_predictions[:10])

print("\nRandom Forest Predictions:")
print(rf_predictions[:10])

#---------------------------------------------------------------------------------------------------------------------

#  Model Evaluation and Comparison 

#---------------------------------------------------------------------------------------------------------------------

#=======================================================
# Calculate evaluation metrics
#=======================================================

# Actual values
y_true = y_test.squeeze()

# Store all predictions
models_predictions = {
    "Logistic Regression": lr_predictions,
    "Decision Tree": dt_predictions,
    "Random Forest": rf_predictions
}

# Evaluate each model
for name, predictions in models_predictions.items():

    # print("\n", "=" * 50)
    # print(name)
    # print("=" * 50)

    accuracy = accuracy_score(y_true, predictions)
    precision = precision_score(y_true, predictions, average="weighted")
    recall = recall_score(y_true, predictions, average="weighted")
    f1 = f1_score(y_true, predictions, average="weighted")

    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1-score:", f1)

#=======================================================
# Generate the classification report
#=======================================================

for name, predictions in models_predictions.items():

    print("\n", "=" * 50)
    print(name)
    print("=" * 50)

    print(classification_report(y_true, predictions))


#=======================================================
# generating actual confusion matrices for our three models
#=======================================================

for name, predictions in models_predictions.items():

    print("\n", name)
    print(confusion_matrix(y_true, predictions))


#=======================================================
# create a model comparison table
#=======================================================

results = []

for name, predictions in models_predictions.items():

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(
            y_true, predictions, average="weighted"
        ),
        "Recall": recall_score(
            y_true, predictions, average="weighted"
        ),
        "F1 Score": f1_score(
            y_true, predictions, average="weighted"
        )
    })

results_df = pd.DataFrame(results)

print(results_df)


#=======================================================
# Cto sort models by f1-scores:
#=======================================================

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

print(results_df)



#-------------------------------------------------------------------------------------------------------------------------------

# Model improvment and Hyperparameter tuning

#-------------------------------------------------------------------------------------------------------------------------------

#=======================================================
#set up cross-validation
#=======================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

#=======================================================
#tune logidtic regression 
#=======================================================

lr_params = {
    "classifier__C": [0.01, 0.1, 1, 10, 100],
    "classifier__class_weight": [None, "balanced"]
}

lr_grid = GridSearchCV(
    estimator=logistic_model,
    param_grid=lr_params,
    scoring="f1_macro",
    cv=cv,
    n_jobs=-1
)

lr_grid.fit(X_train, y_train)

print("Best Logistic Regression Parameters:")
print(lr_grid.best_params_)

print("Best Cross-validation F1-score:")
print(lr_grid.best_score_)

#=======================================================
# tune decision tree
#=======================================================

dt_params = {
    "classifier__max_depth": [3, 5, 10, None],
    "classifier__min_samples_split": [2, 5, 10],
    "classifier__class_weight": [None, "balanced"]
}

dt_grid = GridSearchCV(
    estimator=decision_tree_model,
    param_grid=dt_params,
    scoring="f1_macro",
    cv=cv,
    n_jobs=-1
)

dt_grid.fit(X_train, y_train)

print("Best Decision Tree Parameters:")
print(dt_grid.best_params_)

print("Best Cross-validation F1-score:")
print(dt_grid.best_score_)

#=======================================================
#tune random forest
#=======================================================

rf_params = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [5, 10, None],
    "classifier__min_samples_split": [2, 5],
    "classifier__class_weight": [None, "balanced"]
}

rf_grid = GridSearchCV(
    estimator=random_forest_model,
    param_grid=rf_params,
    scoring="f1_macro",
    cv=cv,
    n_jobs=-1
)

rf_grid.fit(X_train, y_train)

print("Best Random Forest Parameters:")
print(rf_grid.best_params_)

print("Best Cross-validation F1-score:")
print(rf_grid.best_score_)

#=======================================================
# compare tuned models 
#=======================================================

best_models = {
    "Tuned Logistic Regression": lr_grid.best_estimator_,
    "Tuned Decision Tree": dt_grid.best_estimator_,
    "Tuned Random Forest": rf_grid.best_estimator_
}

#=======================================================
# now generate predictions : 
#=======================================================

tuned_predictions = {}

for name, model in best_models.items():

    predictions = model.predict(X_test)

    tuned_predictions[name] = predictions

    print("\n", "=" * 50)
    print(name)
    print("=" * 50)

    print(classification_report(y_test.squeeze(), predictions))

#=======================================================
# comapare old and new models
#=======================================================

all_models = {
    "Original Logistic Regression": logistic_model,
    "Original Decision Tree": decision_tree_model,
    "Original Random Forest": random_forest_model,
    **best_models
}

comparison = []

for name, model in all_models.items():

    predictions = model.predict(X_test)

    comparison.append({
        "Model": name,
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(
            y_true, predictions, average="weighted"
        ),
        "Recall": recall_score(
            y_true, predictions, average="weighted"
        ),
        "F1 Score": f1_score(
            y_true, predictions, average="weighted"
        ),
        "Class 2 Recall": recall_score(
            y_true, predictions, pos_label=2
        )
    })

comparison_df = pd.DataFrame(comparison)

print(comparison_df.sort_values(
    by="Class 2 Recall",
    ascending=False
))


#----------------------------------------------------------------------------------------------------------------------------------------------------------------

# Finalize and save the credit scoring Model

#----------------------------------------------------------------------------------------------------------------------------------------------------------------

#=======================================================
# select the final model 
#=======================================================

final_model = rf_grid.best_estimator_

print("Final model selected: Tuned Random Forest")

#=======================================================
# save the model
#=======================================================

import joblib

joblib.dump(
    final_model,
    "credit_scoring_model.pkl"
)

print("Model saved successfully!")

#=======================================================
# Load the saved model
#=======================================================

loaded_model = joblib.load(
    "credit_scoring_model.pkl"
)

print("Model loaded successfully!")

#=======================================================
# test the loaded model
#=======================================================

sample_data = X_test.iloc[[0]]

prediction = loaded_model.predict(sample_data)

print("Predicted Credit Risk:", prediction[0])
print("Actual Credit Risk:", y_test.iloc[0])

#=======================================================
# check whether the model works 
#=======================================================

print("Prediction successful!")

print("Prediction:", loaded_model.predict(X_test.iloc[:5]))
