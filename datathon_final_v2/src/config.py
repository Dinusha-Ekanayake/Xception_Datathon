"""Paths and global constants.

The raw data is confidential and is never copied into this package. Its location is resolved in this order:
  1. the DATA_DIR environment variable;
  2. a folder named `data` inside the package folder;
  3. a folder named `data` next to the package folder (one level above).
The folder must contain the four organiser sub-folders listed in DATA_SUBFOLDERS.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_SUBFOLDERS = ('General Data', 'Training Data', 'Test Data', 'Submission Templates')


def _has_data(p: Path) -> bool:
    return all((p / s).is_dir() for s in DATA_SUBFOLDERS)


def resolve_data_dir() -> Path:
    env = os.environ.get('DATA_DIR')
    candidates = [Path(env)] if env else [ROOT / 'data', ROOT.parent / 'data']
    for p in candidates:
        if _has_data(p):
            return p
    looked = ', '.join(f'"{p}"' for p in candidates)
    source = 'the DATA_DIR environment variable points to' if env else 'DATA_DIR is not set and the default locations are'
    raise FileNotFoundError(
        f'Raw data not found: {source} {looked}. Set DATA_DIR to the folder that contains the sub-folders '
        + ', '.join(f'"{s}"' for s in DATA_SUBFOLDERS) + '.')


def display_path(p) -> str:
    """Path for printing: relative to the package folder when possible, so logs and notebook outputs carry no machine-specific path."""
    try:
        return Path(os.path.relpath(p, ROOT)).as_posix()
    except ValueError:              # different drive on Windows
        return f'<external>/{Path(p).name}'


DATA_DIR = resolve_data_dir()
MODELS_DIR = Path(os.environ.get('MODELS_DIR', ROOT / 'models'))
SUB_DIR = Path(os.environ.get('SUB_DIR', ROOT / 'submissions'))

GENERAL = DATA_DIR / 'General Data'
TRAIN = DATA_DIR / 'Training Data'
TEST = DATA_DIR / 'Test Data'
TEMPLATES = DATA_DIR / 'Submission Templates'

# Blend weights, fixed by hand. They were looked at on the same two time folds that report the validation score
# (notebooks/Xception_Experiments.ipynb, section 2.1), so they are not an out-of-sample choice.
W_A_LATE = 0.4      # final late prob  = 0.4 * A + 0.6 * B
W_A_SVC = 0.3       # final service    = 0.3 * A + 0.7 * B
