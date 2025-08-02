
---

## ✅ Task 3: Heart Disease Prediction

**File:** `README_Task3_Heart_Disease_Prediction.md`

```markdown
# Task 3: Heart Disease Prediction

## Objective
Predict heart disease presence based on patient medical data.

## Dataset
Heart Disease UCI Dataset (from Kaggle)

---

## 🔧 Instructions and Implementation

### 1. Load and clean data
```python
import pandas as pd
df = pd.read_csv("heart.csv")  # Upload from Kaggle

df.isnull().sum()  # Ensure no missing values

2. EDA
import seaborn as sns
sns.heatmap(df.corr(), annot=True)
sns.countplot(x="target", data=df)


3. Train a classification model
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, roc_curve

X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)



4. Evaluation
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("ROC AUC:", roc_auc_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))


✅ Skills Used
Classification modeling

Medical data analysis

Model evaluation (accuracy, AUC)

Feature interpretation