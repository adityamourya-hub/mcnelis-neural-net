# Contributing

Start by running the synthetic demo and the test suite. Use a virtual environment and install the project in editable mode, or use `uv sync --locked` from the repository root.

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python scripts/smoke_test.py
```

For matching-engine changes, run the CMake build and CTest commands in the [README](README.md#quote-capture-and-replay).

When changing a model, data adapter, or simulator, describe which inputs, time boundaries, and cost assumptions the change affects. Keep fixtures small and identify synthetic observations in the data and docs. Use generated fixtures or a schema sample for reports that involve licensed market data or private account details.

File a bug with the command, Python version, relevant output, and a small reproduction. See the [security policy](SECURITY.md) for credential exposure and vulnerability reports.
