import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import CategoricalNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle
import os
import matplotlib.pyplot as plt

# Fix path properly
base_dir = os.path.dirname(__file__)
data_path = os.path.join(base_dir, "..", "data", "dataset.csv")

# Load dataset
data = pd.read_csv(data_path)

encoders = {}

# Encode ALL columns
for col in data.columns:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    encoders[col] = le

# Split
X = data.iloc[:, :-1]
y = data.iloc[:, -1]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = CategoricalNB()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

# Save model
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(encoders, open("encoders.pkl", "wb"))

# Create graph
plt.figure()
plt.bar(["Accuracy"], [accuracy * 100])
plt.title("Model Accuracy")
plt.xlabel("Metric")
plt.ylabel("Percentage")

# Save graph
graph_path = os.path.join(base_dir, "..", "app", "static", "accuracy.png")
plt.savefig(graph_path)
plt.close()

print("Model trained + graph created")
