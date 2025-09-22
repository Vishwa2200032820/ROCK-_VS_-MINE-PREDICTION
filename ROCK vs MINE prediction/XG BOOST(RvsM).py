import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from xgboost import XGBClassifier, plot_importance
import matplotlib.pyplot as plt
import seaborn as sns

# ✅ Load the dataset (no headers)
data = pd.read_csv('sonar data.csv', header=None)

# ✅ Split Features and Labels
X = data.iloc[:, :-1]
y = data.iloc[:, -1]

# ✅ Encode Labels (R -> 0, M -> 1)
y = LabelEncoder().fit_transform(y)

# ✅ Split Train and Test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# ✅ Scale Features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ✅ Train XGBoost (no use_label_encoder)
xgb_model = XGBClassifier(eval_metric='logloss', random_state=42)
xgb_model.fit(X_train, y_train)

# ✅ Predict
y_pred = xgb_model.predict(X_test)

# ✅ Evaluation Outputs
print(f"\nXGBoost Accuracy: {accuracy_score(y_test, y_pred):.2f}")
print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nPredicted Values:\n", y_pred)

# ✅ Confusion Matrix Visualization
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, cmap='Blues', fmt='d')
plt.title('XGBoost Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

# ✅ Feature Importance Visualization
plt.figure()
plot_importance(xgb_model)
plt.title('XGBoost Feature Importance')
plt.show()

