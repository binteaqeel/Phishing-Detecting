import csv
import re
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

# ==============================
# 1. Load CSV safely (line by line)
# ==============================
rows = []
with open("data/Phishing_Email.csv", "r", encoding="utf-8", errors="ignore") as f:
    reader = csv.DictReader(f)
    for i, row in enumerate(reader):
        # Limit to first 20000 rows for memory safety (you can increase if PC allows)
        if i > 20000:
            break
        text = row.get("Email Text", "")
        label = row.get("Email Type", "")
        rows.append([text, label])

df = pd.DataFrame(rows, columns=["Email Text", "Email Type"])

print("✅ Loaded rows:", len(df))
print("✅ Label distribution:\n", df["Email Type"].value_counts())

# ==============================
# 2. Clean text
# ==============================
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text[:5000]                 # truncate to avoid memory blowup
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " url ", text)
    text = re.sub(r"[^a-z ]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_text"] = df["Email Text"].apply(clean_text)

# ==============================
# 3. Features & Labels
# ==============================
vectorizer = TfidfVectorizer(max_features=1500)   # smaller features = less memory
X = vectorizer.fit_transform(df["clean_text"])
y = df["Email Type"].apply(lambda x: 1 if "phishing" in x.lower() else 0)

# ==============================
# 4. Train-test split
# ==============================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ==============================
# 5. Train model
# ==============================
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# ==============================
# 6. Evaluate
# ==============================
y_pred = model.predict(X_test)

print("\n🎯 Accuracy:", accuracy_score(y_test, y_pred))
print("\n📊 Classification Report:\n", classification_report(y_test, y_pred, target_names=["Safe Email", "Phishing Email"]))
