"""Build <Team>_Datathon.zip from this folder.

Usage: python make_zip.py Xception            # writes ../Xception_Datathon.zip

The zip holds one top-level folder <Team>_Datathon/ with the notebook as <Team>_FinalNotebook.ipynb, the model files,
the submissions, docs, src and requirements. Raw data, virtual environments and caches are never packaged.
"""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SKIP_DIRS = {"__pycache__", ".ipynb_checkpoints", "catboost_info", "data", "venv", ".venv", "env", ".git", ".idea", ".vscode"}
SKIP_FILES = {".gitignore", ".DS_Store", "Thumbs.db"}
SKIP_SUFFIXES = {".pyc", ".zip"}
# Organiser file names: a guard so that confidential raw data can never be packaged by accident.
RAW_DATA_NAMES = {
    "deliveries_train.csv", "route_legs_train.csv", "task1_test_inputs.csv", "route_legs_test.csv",
    "task2a_test_inputs.csv", "task2b_peak_day_scenarios.csv", "task2b_peak_day_fleet.csv", "calendar.csv",
    "district_travel.csv", "outlets.csv", "road_conditions.csv", "service_allowance.csv", "traffic_speed.csv",
    "vehicles.csv",
}
RAW_DATA_DIRS = {"General Data", "Training Data", "Test Data", "Submission Templates"}
REQUIRED = [
    "{team}_FinalNotebook.ipynb", "README.md", "requirements.txt", "train.py", "validate.py",
    "submissions/submission_task1.csv", "submissions/submission_task2a.csv", "submissions/submission_task2b.csv",
    "models/task1_A.joblib", "models/task1_B.joblib", "models/task1_blend.json", "models/task2a_demand.joblib",
    "docs/task2b_policy.md", "docs/data_preprocessing.md", "docs/architecture.md", "docs/ai_tool_disclosure.md",
    "src/inference.py",
]


def package_files() -> list[Path]:
    files = []
    for p in sorted(ROOT.rglob("*")):
        rel = p.relative_to(ROOT)
        if p.is_dir() or SKIP_DIRS & set(rel.parts) or p.name in SKIP_FILES or p.suffix in SKIP_SUFFIXES:
            continue
        if p.name in RAW_DATA_NAMES or RAW_DATA_DIRS & set(rel.parts):
            raise SystemExit(f"refusing to package raw data: {rel}")
        files.append(p)
    return files


def main(team: str) -> Path:
    base = f"{team}_Datathon"
    files = package_files()
    names = {p.relative_to(ROOT).as_posix() for p in files}
    missing = [r.format(team=team) for r in REQUIRED if r.format(team=team) not in names]
    if missing:
        raise SystemExit(f"missing deliverables: {missing}")
    out = ROOT.parent / f"{base}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, f"{base}/{p.relative_to(ROOT).as_posix()}")
    print(f"wrote {out.name}: {len(files)} files, {out.stat().st_size / 1e6:.1f} MB")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
