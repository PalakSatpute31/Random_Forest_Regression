# Random_Forest_Regression
Random Forest Regression is a powerful, ensemble supervised machine learning algorithm used for predicting continuous numerical values. It operates by constructing a multitude of individual Decision Tree Regressors during training and outputting the mean (average) prediction of the individual trees.

[random_forest_regression_readme.md](https://github.com/user-attachments/files/36749772/random_forest_regression_readme.md)

<img width="1100" height="733" alt="random-forest-regression22" src="https://github.com/user-attachments/assets/4396753b-f3da-4834-bca0-21063ab0b429" />


# Random Forest Regression

## 📌 Overview

**Random Forest Regression** is a powerful, ensemble supervised machine learning algorithm used for predicting **continuous numerical values**. It operates by constructing a multitude of individual **Decision Tree Regressors** during training and outputting the **mean (average)** prediction of the individual trees.

By combining **Bootstrap Aggregating (Bagging)** with **Random Feature Selection**, Random Forest drastically reduces the variance and overfitting issues common to standalone Decision Trees—making it one of the most reliable and widely used algorithms for tabular regression tasks.

This repository covers the core intuition, mathematical formulation, key hyperparameters, feature importance, evaluation metrics, and a practical Python implementation using Scikit-Learn.

## 🌲 How It Works

1. **Bootstrap Sampling (Bagging):** Given a training dataset of size $N$, create $B$ new training datasets by sampling $N$ instances **with replacement**. Each tree is trained on a different bootstrap sample.

2. **Random Feature Subspace:** When splitting a node in any given tree, instead of considering *all* $M$ features, the algorithm randomly selects a subset of $m$ features (typically $m = M$ or $m = \frac{M}{3}$ for regression) and finds the split that minimizes error only among those.

3. **Tree Growth:** Each regression tree is grown deep (usually unpruned) to keep bias low. Each leaf node stores the average target value of the training samples that fall into it.

4. **Aggregation (Averaging):** For a new input instance $\mathbf{x}$, every tree in the forest outputs a numerical prediction. The final prediction is the **arithmetic mean** of all tree predictions.

## 🧮 Mathematical Formulation

Let $T_1, T_2, \dots, T_B$ be an ensemble of $B$ decision tree regressors trained on bootstrap samples.

### Ensemble Prediction

The final predicted continuous value $\hat{y}$ for an input vector $\mathbf{x}$ is:

$$
\hat{y} = \frac{1}{B} \sum_{b=1}^{B} T_b(\mathbf{x})
$$

### Splitting Criterion (MSE Reduction)

At each internal node $t$, the algorithm chooses a feature and threshold to split the data into left ($t_L$) and right ($t_R$) child nodes by minimizing the **Mean Squared Error (MSE)** (also known as variance reduction):

$$
\text{MSE}(t) = \frac{1}{n_t} \sum_{i \in t} (y_i - \bar{y}_t)^2
$$

where $n_t$ is the number of samples in node $t$ and $\bar{y}_t$ is the mean target value in node $t$. The best split maximizes:

$$
\Delta \text{MSE} = \text{MSE}(t) - \left( \frac{n_{t_L}}{n_t} \text{MSE}(t_L) + \frac{n_{t_R}}{n_t} \text{MSE}(t_R) \right)
$$

### Out-of-Bag (OOB) Error

Because each tree is trained on a bootstrap sample drawn with replacement, roughly $\frac{1}{e} \approx 36.8\%$ of the original training instances are left out of a tree's sample. These **Out-of-Bag (OOB)** samples can be used as a built-in validation set to compute an internal $R^2$ score without requiring a separate cross-validation split.

## ⚙️ Key Hyperparameters

| Hyperparameter | Description | Typical Tuning Advice |
| :--- | :--- | :--- |
| `n_estimators` | Number of trees in the forest. | More trees generally improve stability and reduce variance until diminishing returns (e.g., `100` to `500`). |
| `criterion` | Function to measure the quality of a split. | `"squared_error"` (default, MSE), `"absolute_error"` (MAE), `"friedman_mse"`, or `"poisson"`. |
| `max_depth` | Maximum depth allowed for each tree. | `None` (full growth) works well, or limit it (e.g., `10`–`30`) to control overfitting and memory. |
| `max_features` | Number of features considered at each split. | Defaults to `1.0` (all features) in Scikit-Learn; try `"sqrt"` or `0.33` to further decorrelate trees. |
| `min_samples_split` | Minimum samples required to split an internal node. | Increase (e.g., `5`–`10`) to make trees more conservative. |
| `min_samples_leaf` | Minimum samples required to be at a leaf node. | Increase to smooth predictions and reduce variance. |
| `oob_score` | Whether to use out-of-bag samples to estimate $R^2$. | Set to `True` for a quick internal validation score. |

## 📊 Evaluation Metrics

Since this is a regression task, evaluate the model using:

* **Mean Absolute Error (MAE):** Average absolute difference between predicted and actual values (robust to outliers).

$$
\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|
$$

* **Mean Squared Error (MSE):** Average squared difference; penalizes larger errors more heavily.

$$
\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2
$$

* **Root Mean Squared Error (RMSE):** Square root of MSE; expressed in the same units as the target variable.

$$
\text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}
$$

* **Coefficient of Determination ($R^2$ Score):** Proportion of the variance in the target variable explained by the model (closer to $1.0$ is better).

$$
R^2 = 1 - \frac{\sum_{i=1}^{n} (y_i - \hat{y}_i)^2}{\sum_{i=1}^{n} (y_i - \bar{y})^2}
$$

## 🚀 Quick Start & Implementation

### Prerequisites

Install the required Python libraries:

```bash
pip install numpy pandas scikit-learn
```

### Example Python Code

```python
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load dataset
data = fetch_california_housing(as_frame=True)
X = data.data
y = data.target

# 2. Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Initialize and train the Random Forest Regressor
rf_model = RandomForestRegressor(
    n_estimators=200,
    criterion="squared_error",
    oob_score=True,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)

# 4. Make predictions
y_pred = rf_model.predict(X_test)

# 5. Evaluate the model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print(f"OOB R² Score:   {rf_model.oob_score_:.4f}")
print(f"Test MAE:       {mae:.4f}")
print(f"Test RMSE:      {rmse:.4f}")
print(f"Test R² Score:  {r2:.4f}\n")

# 6. Top 5 Most Important Features
importances = pd.Series(rf_model.feature_importances_, index=X.columns)
print("Top 5 Features:")
print(importances.sort_values(ascending=False).head(5))
```

## 📂 Repository Structure

```text
├── data/                   # Dataset files (CSV, Excel, etc.)
├── notebooks/              # Jupyter Notebooks with EDA & experiments
├── src/                    # Training, tuning, and evaluation scripts
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```

## 🛠️ Pros and Cons

### ✅ Advantages

* **High Accuracy & Robustness:** Captures complex non-linear relationships and feature interactions out of the box.
* **Resistant to Overfitting:** Averaging many decorrelated trees significantly reduces variance compared to a single Decision Tree.
* **No Feature Scaling Needed:** Tree-based splits are invariant to monotonic feature transformations (no need for `StandardScaler` or `MinMaxScaler`).
* **Built-in Feature Importance:** Naturally quantifies how much each feature contributes to reducing variance.

### ❌ Limitations

* **Cannot Extrapolate:** Predictions are strictly bounded by the minimum and maximum target values seen in the training data.
* **Lower Interpretability:** Acts more like a "black box" when hundreds of trees are combined.
* **Memory & Prediction Latency:** Storing many deep trees consumes more memory and can be slower at inference time than linear models.

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the [issues page](../../issues) or submit a pull request.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
