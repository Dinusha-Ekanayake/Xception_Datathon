"""Write standard-pickle copies (.pkl) of the four saved model files, for readers that use pickle.load.

    python -m src.export_pickle

The .joblib files written by train.py remain the reference. joblib stores numpy arrays outside the pickle stream, so
plain pickle.load cannot read task1_A, task1_B or the fallback model; each .pkl holds the same fitted object in the
standard pickle format (protocol 4). After writing, the script rebuilds the submission files from the .pkl copies
(src.inference.check) and exits with status 1 unless they are identical. Load either kind from this folder, so that the
src package is importable, and only from a trusted source.
"""
import pickle
import sys
import joblib

from . import config as C, inference

NAMES = ['task1_A', 'task1_B', 'task1_B_no_road_conditions', 'task2a_demand']


def main():
    for n in NAMES:
        obj = joblib.load(C.MODELS_DIR / f'{n}.joblib')     # the package's own model files (trusted source)
        with open(C.MODELS_DIR / f'{n}.pkl', 'wb') as fh:
            pickle.dump(obj, fh, protocol=4)
        print(f'models/{n}.pkl written ({(C.MODELS_DIR / f"{n}.pkl").stat().st_size / 1e6:.1f} MB)')
    with open(C.MODELS_DIR / 'task1_B_no_road_conditions.pkl', 'rb') as fh:
        fallback = pickle.load(fh)
    return inference.check(inference.load_models(fmt='pkl'), fallback)


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
