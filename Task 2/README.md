
---

## ✅ Task 2: Predict Future Stock Prices (Short-Term)

**File:** `README_Task2_Stock_Prediction.md`

```markdown
# Task 2: Predict Future Stock Prices (Short-Term)

## Objective
Use historical stock data to predict the next day’s closing price using regression.

## Dataset
Historical stock data fetched via the `yfinance` library.

---

## 🔧 Instructions and Implementation

### 1. Install and import libraries
```python
!pip install yfinance scikit-learn
import yfinance as yf
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt


2. Load stock data

data = yf.download("AAPL", start="2020-01-01", end="2023-01-01")

3. Prepare features
data["Target"] = data["Close"].shift(-1)
features = ["Open", "High", "Low", "Volume"]

X = data[features][:-1]
y = data["Target"][:-1]

4. Train model

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
model = RandomForestRegressor()
model.fit(X_train, y_train)


5. Predict and visualize

predictions = model.predict(X_test)
plt.plot(y_test.values, label="Actual")
plt.plot(predictions, label="Predicted")
plt.legend()

✅ Skills Used
Time series regression

Data fetching via API

RandomForest modeling

Visualization of predictions