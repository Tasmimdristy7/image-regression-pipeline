from image_regression.data import create_dataset
from image_regression.model import train_model
from image_regression.robustness import run_robustness_suite


def test_robustness_suite_degrades_gracefully():
    X, y = create_dataset(n_samples=90, size=64, noise_level=4.0, random_state=2)
    model = train_model(X, y)
    report = run_robustness_suite(model, X, y)
    assert report["clean"]["mae"] < 2.5
    assert report["noise"]["mae"] < 4.75
    assert report["occlusion"]["mae"] < 0.6
