# Food Service EDL Demo

[![CI](https://github.com/caymarheng/edl-mlp/actions/workflows/ci.yml/badge.svg)](https://github.com/caymarheng/edl-mlp/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Open-source implementation of a **multimodal EDL-MLP** model for **uncertainty-aware high-risk food service inspection prediction**.

## What is included

- a ready-to-run food service inspection dataset;
- precomputed leakage-free historical text embeddings;
- the full multimodal `EDL-MLP` implementation with:
  - categorical embeddings,
  - numeric historical features,
  - historical-text representation,
  - evidential output with Dirichlet uncertainty.

## Dataset

The repository includes a bundled food service inspection dataset with:

- `11,993` inspection events;
- `4,829` unique establishments;
- train / validation / test splits;
- historical text vectors with dimension `384`.

Dataset metadata is stored in [`data/demo_subset_meta.json`](data/demo_subset_meta.json).

## Project structure

```text
food_service_edl_demo/
|- data/
|  |- demo_modeling.csv
|  |- demo_text_embeddings.npz
|  `- demo_subset_meta.json
|- results/
|- src/
|  `- food_service_edl_demo/
|     |- __init__.py
|     |- data.py
|     |- metrics.py
|     `- model.py
|- train_demo.py
|- predict_demo.py
|- pyproject.toml
|- requirements.txt
`- README.md
```

## Installation

```bash
pip install -r requirements.txt
```

Or install it as a local package:

```bash
pip install -e .
```

## Train the demo model

```bash
python train_demo.py
```

This command:

1. loads the bundled dataset,
2. trains the multimodal `EDL-MLP`,
3. selects the classification threshold on the validation split,
4. reports test-set metrics,
5. saves predictions and a trained checkpoint.

## Run the smoke test

```bash
python -m unittest discover -s tests -p "test_*.py"
```

This quick test checks that the bundled demo data loads correctly, the multimodal
`EDL-MLP` can run a forward pass, and the evidential loss remains finite on a
small batch.

## Model definition

The demo follows the paper methodology:

1. **Categorical block**  
   county, city, food service type, food service description, and inspection type are mapped to learned embeddings.

2. **Numeric history block**  
   the model uses only leakage-free historical numeric features, such as prior inspection counts, lagged violations, historical averages, and recent rolling summaries.

3. **Historical text block**  
   the demo bundle includes precomputed text vectors from prior inspection comments only. The current inspection comment is never used to predict the current label.

4. **Evidential head**  
   instead of a standard sigmoid output, the network produces nonnegative class evidence and converts it to Dirichlet parameters. Predictive uncertainty is derived from the total evidence mass.

## Outputs

After training, the following files are generated:

- `results/demo_results.json`
- `results/demo_results.txt`
- `results/demo_predictions.csv`
- `results/demo_model.pt`

## Run inference from a saved checkpoint

After training, you can reload the saved model and score a few held-out examples:

```bash
python predict_demo.py
```

This prints high-risk examples from the test split together with:

- predicted probability,
- evidential uncertainty,
- true label.

## License

MIT
