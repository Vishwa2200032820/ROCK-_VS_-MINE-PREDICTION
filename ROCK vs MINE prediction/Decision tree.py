import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

# Load the data properly (no headers)
data = pd.read_csv('sonar data.csv', header=None)

# Split features and labels manually
X = data.iloc[:, :-1]   # First 60 columns -> Features
y = data.iloc[:, -1]    # Last column -> 'R' or 'M'

# Encode labels (R -> 0, M -> 1)
y = LabelEncoder().fit_transform(y)

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# Scale the features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Decision Tree Classifier
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)

# Predictions and Evaluation
y_pred = dt_model.predict(X_test)

print(f"\nDecision Tree Accuracy: {accuracy_score(y_test, y_pred):.2f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("\nPredicted Values:\n", y_pred)

# Visualize Decision Tree
plt.figure(figsize=(12, 8))
plot_tree(dt_model, filled=True)
plt.show()




