"""Binary logistic regression trained with batch gradient descent."""

import numpy as np


class MyOwnLogisticRegression:
    def __init__(self, learning_rate=0.001, n_iters=1000):
        self.lr = learning_rate
        self.n_iters = n_iters
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0

        for _ in range(self.n_iters):
            probabilities = self._sigmoid(X @ self.weights + self.bias)
            residuals = probabilities - y
            weight_gradient = (X.T @ residuals) / n_samples
            bias_gradient = residuals.mean()
            self.weights -= self.lr * weight_gradient
            self.bias -= self.lr * bias_gradient

    def predict(self, X):
        probabilities = self._sigmoid(X @ self.weights + self.bias)
        return (probabilities > 0.5).astype(int)

    def _sigmoid(self, z):
        return np.exp(-np.logaddexp(0.0, -z))
