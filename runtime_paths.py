"""Locate an unchanged SigmaDock checkout; artifacts belong to this project."""
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
candidate = Path(os.environ.get('SIGMADOCK_ROOT', str(PROJECT_ROOT.parent / 'sigmadock'))).expanduser().resolve()
if (candidate / 'src/sigmadock').is_dir():
    sys.path.insert(0, str(candidate / 'src'))
SIGMADOCK_ROOT = candidate
