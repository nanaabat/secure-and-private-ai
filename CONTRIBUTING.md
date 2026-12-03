# Contributing

These notebooks are coursework from Udacity's Secure and Private AI course, published so the differential-privacy lesson can be read and run. Issues and small pull requests are welcome.

## Setup

Use the environment in the README. It was verified on Python 3.12 with the pins in `requirements.txt`.

## Changes that help

- Fixes that keep Section 1 running on current PyTorch and NumPy: removed APIs, mistakes in the privacy accounting, and short comments next to a mechanism.
- Corrections to the README when a command or a definition does not match the notebooks or the versions you actually ran.

## Changes to leave alone

Sections 2, 3, 4, and 4b call the PySyft 0.1/0.2 API (`TorchHook`, `VirtualWorker`, `.send`, `.share`, `KerasHook`, `TFEWorker`). That API cannot be installed on current Python. Please leave those notebooks as the 2019 lesson. A port to current PySyft, Opacus, or another library is a different project; open an issue before starting one.

Cells that say "try this project here" and are followed by an empty cell are unfinished exercises from the original coursework. Leave them empty, or add a solution in a new cell and say that you added it.

## Notebook style

Keep the lesson's voice. Match the code around your edit. Prefer a one-line compatibility fix to a rewrite. Do not commit `.venv/`, `data/` (the MNIST download), or `.ipynb_checkpoints/`.

## Checking a change

From an environment created with `requirements.txt`:

```bash
python -c "import torch, torchvision, numpy; print(torch.__version__, torchvision.__version__, numpy.__version__)"
```

Run Section 1 from the top through the Laplace mechanism. It should finish. The cell that imports `pate` still raises `ModuleNotFoundError`. The MNIST cells can be run on their own: `train_data` has shape `(60000, 28, 28)` and `test_data` has shape `(10000, 28, 28)`.
