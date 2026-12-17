import pandas as pd
import joblib
import pandas as pd
import joblib

from ucimlrepo import fetch_ucirepo

# Load the saved model
model = joblib.load("credit_scoring_model.pkl")

print("Credit Scoring Model loaded successfully!")

# Display required input features
print("\nRequired customer features:")

print(model.feature_names_in_)

print("\nTotal number of features:")
print(len(model.feature_names_in_))

# Fetch German Credit dataset
german_credit = fetch_ucirepo(id=144)

# Get input features
X_data = german_credit.data.features

print("\nDataset loaded successfully!")

print("\nFeature data types:")
print(X_data.dtypes)

print("\nUnique values of each feature:")

for column in X_data.columns:
    print(f"\n{column}:")
    print(X_data[column].unique()[:20])



# Separate categorical and numerical features

categorical_features = [
    "Attribute1", "Attribute3", "Attribute4",
    "Attribute6", "Attribute7", "Attribute9",
    "Attribute10", "Attribute12", "Attribute14",
    "Attribute15", "Attribute17", "Attribute19",
    "Attribute20"
]

numerical_features = [
    "Attribute2", "Attribute5", "Attribute8",
    "Attribute11", "Attribute13", "Attribute16",
    "Attribute18"
]

# Store customer information
customer_data = {}

print("\n========== CUSTOMER DETAILS ==========")

for column in model.feature_names_in_:

    if column in categorical_features:

        valid_values = sorted(X_data[column].unique())

        print(f"\n{column} - Available options: {valid_values}")

        while True:
            value = input(f"Enter {column}: ").strip()

            if value in [str(v) for v in valid_values]:
                customer_data[column] = value
                break
            else:
                print("Invalid option! Please enter a valid value.")

    else:

        min_value = X_data[column].min()
        max_value = X_data[column].max()

        while True:
            try:
                value = int(input(
                    f"\nEnter {column} ({min_value} to {max_value}): "
                ))

                if value < min_value or value > max_value:
                    print("Value outside the dataset range. Try again.")
                    continue

                customer_data[column] = value
                break

            except ValueError:
                print("Please enter a valid whole number.")

print("\nCustomer information collected successfully!")

# Convert customer data into a DataFrame
customer_df = pd.DataFrame(
    [customer_data],
    columns=model.feature_names_in_
)

print("\nCustomer Data:")
print(customer_df)

# Separate categorical and numerical features

categorical_features = [
    "Attribute1", "Attribute3", "Attribute4",
    "Attribute6", "Attribute7", "Attribute9",
    "Attribute10", "Attribute12", "Attribute14",
    "Attribute15", "Attribute17", "Attribute19",
    "Attribute20"
]

numerical_features = [
    "Attribute2", "Attribute5", "Attribute8",
    "Attribute11", "Attribute13", "Attribute16",
    "Attribute18"
]

# Store customer information
customer_data = {}

print("\n========== CUSTOMER DETAILS ==========")

for column in model.feature_names_in_:

    if column in categorical_features:

        valid_values = sorted(X_data[column].unique())

        print(f"\n{column} - Available options: {valid_values}")

        while True:
            value = input(f"Enter {column}: ").strip()

            if value in [str(v) for v in valid_values]:
                customer_data[column] = value
                break
            else:
                print("Invalid option! Please enter a valid value.")

    else:

        min_value = X_data[column].min()
        max_value = X_data[column].max()

        while True:
            try:
                value = int(input(
                    f"\nEnter {column} ({min_value} to {max_value}): "
                ))

                if value < min_value or value > max_value:
                    print("Value outside the dataset range. Try again.")
                    continue

                customer_data[column] = value
                break

            except ValueError:
                print("Please enter a valid whole number.")

print("\nCustomer information collected successfully!")



# Make credit risk prediction
prediction = model.predict(customer_df)[0]

# Get prediction probabilities
probabilities = model.predict_proba(customer_df)[0]

# Display prediction
print("\n========== CREDIT RISK PREDICTION ==========")

if prediction == 1:
    print("Predicted Credit Risk: GOOD")
elif prediction == 2:
    print("Predicted Credit Risk: BAD")

# Display probability of each class
print("\nPrediction Probabilities:")

for class_label, probability in zip(model.classes_, probabilities):

    if class_label == 1:
        print(f"Good Credit Risk: {probability * 100:.2f}%")

    elif class_label == 2:
        print(f"Bad Credit Risk: {probability * 100:.2f}%")

print("\nPrediction completed successfully!")


