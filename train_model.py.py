
# CREDIT CARD FRAUD DETECTION
# RANDOM FOREST MODEL TRAINING


import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef
)


# 1. LOAD THE DATASET


data = pd.read_csv("creditcard (1) (1).csv")

print("Dataset loaded successfully!")
print("Dataset shape:", data.shape)


# 2. REMOVE MISSING VALUES


data = data.dropna()

print("Dataset shape after removing missing values:", data.shape)


# 3. SEPARATE FEATURES AND TARGET


X = data.drop("Class", axis=1)
y = data["Class"]

print("\nFeature names:")
print(X.columns.tolist())

print("\nNumber of features:", X.shape[1])


# 4. SPLIT DATA

xTrain, xTest, yTrain, yTest = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining data:", xTrain.shape)
print("Testing data:", xTest.shape)


# 5. TRAIN RANDOM FOREST


rfc = RandomForestClassifier(
    random_state=42
)

print("\nTraining Random Forest model...")

rfc.fit(xTrain, yTrain)

print("Model trained successfully!")


# 6. MAKE PREDICTIONS


yPred = rfc.predict(xTest)


# 7. EVALUATE MODEL


accuracy = accuracy_score(yTest, yPred)
precision = precision_score(yTest, yPred)
recall = recall_score(yTest, yPred)
f1 = f1_score(yTest, yPred)
mcc = matthews_corrcoef(yTest, yPred)

print("\n==========================================")
print("MODEL EVALUATION")
print("==========================================")

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)
print("MCC:", mcc)

print("\nClassification Report:")
print(classification_report(yTest, yPred))


# 8. CHECK FEATURE NAMES


print("\n==========================================")
print("MODEL FEATURE INFORMATION")
print("==========================================")

print("Number of features:", rfc.n_features_in_)

if hasattr(rfc, "feature_names_in_"):
    print("\nFeature names stored in model:")
    print(rfc.feature_names_in_)
else:
    print("\nERROR: Feature names were NOT stored.")


# 9. SAVE THE MODEL


joblib.dump(rfc, "fraud_model.pkl")

print("\n==========================================")
print("MODEL SAVED SUCCESSFULLY!")
print("==========================================")

print("Saved as: fraud_model.pkl")