# Contributing

Thanks for contributing to this demo repository.

This project is intentionally small and focused. Please keep contributions aligned
with the repository goal: a clean and easy-to-run implementation of the
multimodal `EDL-MLP` model for uncertainty-aware high-risk food service
inspection prediction.

## Scope

Good contributions include:

- bug fixes;
- readability improvements;
- small usability improvements for training or inference;
- lightweight tests and documentation updates.

Out of scope for this repository:

- full paper reproduction pipelines;
- large benchmark suites;
- heavyweight infrastructure unrelated to the demo.

## Development notes

1. Install dependencies:

```bash
pip install -r requirements.txt
pip install -e .
```

2. Run the smoke tests before submitting changes:

```bash
python -m unittest discover -s tests -p "test_*.py"
```

3. If you modify training or inference behavior, please update `README.md`
   accordingly.

## Pull requests

When opening a pull request, please include:

- a short summary of the change;
- the reason for the change;
- any impact on the demo outputs or usage instructions.
