# Third-party notices

This project uses and adapts SigmaDock:
https://github.com/alvaroprat97/sigmadock

Copyright (c) 2026, Alvaro Prat Balasch
Licensed under the BSD 3-Clause License; see LICENSE.

`run_sample.py` adapts upstream `scripts/sample.py`; `guided_sampling.py` adapts
upstream `src/sigmadock/diff/sampling.py`. Other project modules interface with
SigmaDock runtime data and implement the rigid-body physics correction experiment.
The original checkout remains an external dependency and is not modified.

RDKit, PyTorch, PyTorch Geometric, PyTorch Lightning, Hydra and PoseBusters are
external dependencies with their respective licenses. No model weights or datasets
are redistributed here. This project is not an official SigmaDock release.
