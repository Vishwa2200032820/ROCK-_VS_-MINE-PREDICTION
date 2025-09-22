import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import log_loss, accuracy_score

# Load Sonar dataset (update your file path accordingly)
url = r"C:\Users\91868\PycharmProjects\machine learning\ROCK vs MINE prediction\Sonar data.csv"
data = pd.read_csv(url, header=None)

# Prepare Data
X = data.iloc[:, :-1]
y = data.iloc[:, -1].map({'R': 0, 'M': 1})

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Initialize SGDClassifier
model = SGDClassifier(loss='log_loss', learning_rate='constant', eta0=0.01, random_state=42, warm_start=True)

# Track log loss over epochs
epochs = 30
losses = []

for epoch in range(epochs):
    model.partial_fit(X_train, y_train, classes=[0, 1])

    # Predict probabilities for log loss
    y_pred_prob = model.predict_proba(X_train)
    loss = log_loss(y_train, y_pred_prob)
    losses.append(loss)

# Final Accuracy on Test Data
y_test_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_test_pred)
print("Final Test Accuracy after training:", accuracy)

# Plot Log Loss over Epochs
plt.plot(range(1, epochs + 1), losses, marker='o', color='red')
plt.title("Log Loss Reduction over Epochs (SGD on Sonar Dataset)")
plt.xlabel("Epoch")
plt.ylabel("Log Loss")
plt.grid(True)
plt.show()
