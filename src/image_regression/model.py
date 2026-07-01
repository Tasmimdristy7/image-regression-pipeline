from math import sqrt
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error
from .features import ImageFeatureExtractor


def build_pipeline(alpha=1.0):
    """Build a reusable pipeline for image regression."""
    return Pipeline(
        [
            ("features", ImageFeatureExtractor()),
            ("regressor", Ridge(alpha=alpha, random_state=0)),
        ]
    )


def train_model(X, y, alpha=1.0):
    """Train the regression pipeline on images and targets."""
    pipeline = build_pipeline(alpha=alpha)
    pipeline.fit(X, y)
    return pipeline


def evaluate_model(model, X, y):
    """Return MAE and RMSE for a fitted model."""
    predictions = model.predict(X)
    mae = mean_absolute_error(y, predictions)
    mse = mean_squared_error(y, predictions)
    return {"mae": float(mae), "rmse": float(sqrt(mse))}
