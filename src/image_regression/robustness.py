from .data import corrupt_image_noise, corrupt_image_occlusion
from .model import evaluate_model


def robustness_check(model, X, y, corrupt_fn, **corrupt_kwargs):
    """Evaluate a model under a corruption function."""
    corrupted = [corrupt_fn(image, **corrupt_kwargs) for image in X]
    return evaluate_model(model, corrupted, y)


def run_robustness_suite(model, X, y):
    """Run a small robustness suite and return a report."""
    report = {
        "clean": evaluate_model(model, X, y),
        "noise": robustness_check(model, X, y, corrupt_image_noise, sigma=10.0),
        "occlusion": robustness_check(model, X, y, corrupt_image_occlusion, occlusion_fraction=0.16),
    }
    return report
