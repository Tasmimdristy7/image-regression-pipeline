import json
import joblib
import click
from .data import create_dataset
from .model import train_model, evaluate_model
from .report import generate_dashboard
from .robustness import run_robustness_suite


@click.group()
def cli():
    """Image regression CLI for training, inference, report generation, and robustness validation."""
    pass


@cli.command()
@click.option("--model-path", default="model.joblib", help="Path to save the trained model.")
@click.option("--samples", default=350, help="Number of synthetic samples to generate.")
@click.option("--size", default=64, help="Image size in pixels.")
@click.option("--noise", default=8.0, help="Noise level for training images.")
def train(model_path, samples, size, noise):
    """Train a regression pipeline on synthetic images."""
    X, y = create_dataset(n_samples=samples, size=size, noise_level=noise)
    model = train_model(X, y)
    metrics = evaluate_model(model, X, y)
    joblib.dump(model, model_path)
    click.echo(f"Saved model to {model_path}")
    click.echo(json.dumps(metrics, indent=2))


@cli.command()
@click.option("--model-path", default="model.joblib", help="Path to the trained model.")
def predict(model_path):
    """Predict a value for a synthetic sample using a saved model."""
    model = joblib.load(model_path)
    X, y = create_dataset(n_samples=1, size=64, noise_level=0.0, random_state=123)
    prediction = model.predict(X)[0]
    click.echo(f"prediction={prediction:.3f}")
    click.echo(f"target={y[0]:.3f}")


@cli.command()
@click.option("--model-path", default="model.joblib", help="Path to the trained model.")
@click.option("--samples", default=120, help="Evaluation sample count.")
@click.option("--size", default=64, help="Image size for robustness tests.")
@click.option("--noise", default=6.0, help="Noise level for clean validation data.")
def robustness(model_path, samples, size, noise):
    """Run robustness checks with noise and occlusions."""
    model = joblib.load(model_path)
    X, y = create_dataset(n_samples=samples, size=size, noise_level=noise, random_state=7)
    report = run_robustness_suite(model, X, y)
    click.echo(json.dumps(report, indent=2))


@cli.command()
@click.option("--output", default="dashboard.html", help="Path to write the dashboard HTML report.")
@click.option("--samples", default=120, help="Number of synthetic samples to generate for the dashboard.")
@click.option("--size", default=64, help="Image size in pixels for the dashboard dataset.")
@click.option("--noise", default=4.0, help="Noise level for the dashboard dataset.")
def dashboard(output, samples, size, noise):
    """Generate a static HTML dashboard summarizing training and robustness metrics."""
    report_path = generate_dashboard(output_path=output, samples=samples, size=size, noise=noise)
    click.echo(f"Generated dashboard at {report_path}")
