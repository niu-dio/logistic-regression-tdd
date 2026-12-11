import numpy as np
import pytest

from logistic_regression import MyOwnLogisticRegression


@pytest.mark.parametrize(
    ("spread", "minimum_accuracy"),
    [(0.35, 0.95), (1.0, 0.90)],
    ids=["separable", "overlapping-course-data"],
)
def test_logistic_regression_on_synthetic_data(spread, minimum_accuracy):
    rng = np.random.RandomState(42)
    class_0 = spread * rng.randn(100, 2) + [1, 1]
    class_1 = spread * rng.randn(100, 2) + [3, 3]
    X = np.vstack([class_0, class_1])
    y = np.repeat([0, 1], 100)

    model = MyOwnLogisticRegression(learning_rate=0.1, n_iters=2000)
    model.fit(X, y)
    assert np.mean(model.predict(X) == y) > minimum_accuracy


def test_predict_returns_correct_shape():
    model = MyOwnLogisticRegression()
    X = np.array([[1, 2], [2, 3], [3, 4]])
    y = np.array([0, 1, 0])
    model.fit(X, y)
    predictions = model.predict(X)

    assert predictions.shape == y.shape
    assert set(predictions) <= {0, 1}
