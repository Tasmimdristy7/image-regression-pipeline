from pathlib import Path
from .data import create_dataset
from .model import train_model
from .robustness import run_robustness_suite


def _render_dashboard_html(report, metadata):
    clean = report["clean"]
    noise = report["noise"]
    occlusion = report["occlusion"]
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Image Regression Dashboard</title>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 2rem; line-height: 1.5; }}
    table {{ border-collapse: collapse; width: min(100%, 720px); margin-bottom: 1.5rem; }}
    th, td {{ border: 1px solid #ccc; padding: 0.75rem 1rem; text-align: left; }}
    th {{ background: #f4f4f7; }}
    .panel {{ max-width: 760px; margin-bottom: 1.5rem; }}
    .panel h2 {{ margin-top: 0; }}
    .note {{ color: #555; }}
  </style>
</head>
<body>
  <h1>Image Regression Dashboard</h1>
  <p class="note">This report summarizes a synthetic image regression pipeline trained on circle images and evaluated for clean, noisy, and occluded inputs.</p>

  <div class="panel">
    <h2>Dataset & pipeline</h2>
    <ul>
      <li><strong>Samples:</strong> {metadata['samples']}</li>
      <li><strong>Image size:</strong> {metadata['size']}x{metadata['size']} pixels</li>
      <li><strong>Training noise:</strong> {metadata['noise']}</li>
      <li><strong>Target:</strong> circle radius in pixels</li>
      <li><strong>Model:</strong> `sklearn` pipeline with handcrafted image features + Ridge regression</li>
    </ul>
  </div>

  <div class="panel">
    <h2>Evaluation metrics</h2>
    <table>
      <thead>
        <tr><th>Condition</th><th>MAE</th><th>RMSE</th></tr>
      </thead>
      <tbody>
        <tr><td>Clean</td><td>{clean['mae']:.4f}</td><td>{clean['rmse']:.4f}</td></tr>
        <tr><td>Noise</td><td>{noise['mae']:.4f}</td><td>{noise['rmse']:.4f}</td></tr>
        <tr><td>Occlusion</td><td>{occlusion['mae']:.4f}</td><td>{occlusion['rmse']:.4f}</td></tr>
      </tbody>
    </table>
  </div>

  <div class="panel">
    <h2>Reproducible commands</h2>
    <pre>python -m image_regression.cli train --model-path model.joblib
python -m image_regression.cli predict --model-path model.joblib
python -m image_regression.cli robustness --model-path model.joblib
python -m image_regression.cli dashboard --output dashboard.html</pre>
  </div>

  <footer>
    <p class="note">Open this file in a browser to view the dashboard.</p>
  </footer>
</body>
</html>"""


def generate_dashboard(output_path="dashboard.html", samples=120, size=64, noise=4.0, random_state=5):
    """Train a model and write a static dashboard report."""
    X, y = create_dataset(n_samples=samples, size=size, noise_level=noise, random_state=random_state)
    model = train_model(X, y)
    report = run_robustness_suite(model, X, y)
    metadata = {
        "samples": samples,
        "size": size,
        "noise": noise,
        "random_state": random_state,
    }
    html = _render_dashboard_html(report, metadata)
    output_file = Path(output_path)
    output_file.write_text(html, encoding="utf-8")
    return output_file
