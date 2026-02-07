import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# Sample data
X = np.array([1, 2, 3, 4, 5]).reshape(-1, 1)
y = np.array([2, 4, 6, 8, 10])

# Create and train model
model = LinearRegression()
model.fit(X, y)

# Prediction
X_test = np.array([6, 7, 8]).reshape(-1, 1)
y_pred = model.predict(X_test)

print("Predictions for 6, 7, 8:", y_pred)

# Plot
plt.scatter(X, y)
plt.plot(X, model.predict(X), linewidth=2)
plt.xlabel("X")
plt.ylabel("y")
plt.title("Linear Regression using scikit-learn")
plt.show()