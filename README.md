# Image Regression Pipeline

A minimal repo demonstrating a complete image regression workflow, with a clean pipeline, prediction tooling, and reliability checks.

## What this repo shows

- Synthetic image generation for a regression target (circle radius)
- A reusable `sklearn` pipeline with handcrafted image features
- CLI tooling for training, inference, robustness validation, and dashboard generation
- Static dashboard output that makes results easy to understand for new visitors
- Unit tests that verify performance and degradation behavior

## Why this is useful

This repository is designed to be clear and inspectable:

- `prediction` demonstrates end-to-end inference from image data
- `tooling` shows practical CLI commands for model workflow
- `reliability` is captured with explicit robustness checks and a dashboard output

## Quickstart

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Train the model:

```bash
python -m image_regression.cli train --model-path model.joblib
```

Generate a static dashboard report:

```bash
python -m image_regression.cli dashboard --output dashboard.html
```

Open `dashboard.html` in your browser to see metrics for clean, noisy, and occluded inputs.

Predict a sample value from a synthetic image:

```bash
python -m image_regression.cli predict --model-path model.joblib
```

Run robustness checks:

```bash
python -m image_regression.cli robustness --model-path model.joblib
```

## Project structure

- `src/image_regression/`
  - `data.py`: synthetic image generation and corruption helpers
  - `features.py`: handcrafted image feature extraction
  - `model.py`: pipeline construction, training, and evaluation
  - `robustness.py`: robustness checks for noise and occlusion
  - `report.py`: static dashboard generation
  - `cli.py`: command-line interface for the workflow
- `tests/`: automated tests for pipeline and robustness behavior
- `requirements.txt`: Python dependencies
- `pytest.ini`: test setup

## Recommended first path for visitors

1. Install dependencies
2. Run `train`
3. Run `dashboard`
4. Open `dashboard.html`
5. Inspect source files under `src/image_regression/`

This gives a quick and clear view of the full pipeline from data generation through reliability validation.
``