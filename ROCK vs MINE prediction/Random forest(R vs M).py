import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# ✅ Load the data (no headers)
data = pd.read_csv('sonar data.csv', header=None)

# ✅ Split Features and Labels
X = data.iloc[:, :-1]   # First 60 columns = features
y = data.iloc[:, -1]    # Last column = 'R' or 'M'

# ✅ Encode Labels (R -> 0, M -> 1)
y = LabelEncoder().fit_transform(y)

# ✅ Split into train and test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=200)

# ✅ Scale the features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ✅ Train Random Forest
rf_model = RandomForestClassifier(random_state=200)
rf_model.fit(X_train, y_train)

# ✅ Predict
y_pred = rf_model.predict(X_test)

# ✅ Outputs
print(f"\nRandom Forest Accuracy: {accuracy_score(y_test, y_pred):.2f}")
print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nPredicted Values:\n", y_pred)

# ✅ Confusion Matrix Visualization
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, cmap='Blues', fmt='d')
plt.title('Random Forest Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

# ✅ Feature Importance
importances = rf_model.feature_importances_
print("\nFeature Importances:")
for idx, importance in enumerate(importances):
    print(f"Feature {idx + 1}: {importance:.4f}")
