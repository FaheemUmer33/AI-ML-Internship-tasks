# Task 1: Exploring and Visualizing a Simple Dataset

## Objective
Understand how to load, inspect, and visualize a dataset to explore data trends and distributions.

## Dataset
Iris Dataset (can be loaded using seaborn or CSV)

---

## 🔧 Instructions and Implementation

### 1. Load the dataset
```python
import seaborn as sns
import pandas as pd

df = sns.load_dataset("iris")

2. Inspect the dataset
print(df.shape)
print(df.columns)
print(df.head())
df.info()
df.describe()

3. Visualizations
🔹 Scatter Plot

sns.pairplot(df, hue="species")

🔹 Histograms

df.hist(figsize=(10, 6))


🔹 Box Plots
import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))
sns.boxplot(data=df)

✅ Skills Used
Data loading with pandas/seaborn

Statistical summaries

Data visualization using matplotlib and seaborn