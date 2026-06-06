import pandas as pd
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix

# Load Dataset
data = pd.read_csv("phishing_emails.csv")

# Features and Labels
X = data["email"]
y = data["label"]

# Convert text into numerical features
vectorizer = TfidfVectorizer()

X_vectorized = vectorizer.fit_transform(X)

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized, y,
    test_size=0.2,
    random_state=42
)

# Train Model
model = MultinomialNB()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", round(accuracy * 100, 2), "%")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# Test Email
sample_email = [
    "Your account has been suspended. Click here to verify immediately."
]

sample_vector = vectorizer.transform(sample_email)

prediction = model.predict(sample_vector)

print("\nEmail Prediction:")

if prediction[0] == 1:
    print("⚠️ Phishing Email")
else:
    print("✅ Safe Email")