import pytest
from image_regression.data import create_dataset
from image_regression.model import train_model, evaluate_model


def test_image_regression_pipeline_has_low_error():
    X, y = create_dataset(n_samples=120, size=64, noise_level=4.0, random_state=1)
    model = train_model(X, y)
    metrics = evaluate_model(model, X, y)
    assert metrics["mae"] < 2.5
    assert metrics["rmse"] < 3.5
