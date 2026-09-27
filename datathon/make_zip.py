"""Build <Team>_Datathon.zip from the working tree (not a git export).

models/ and submissions/ are git-ignored because the repository is public and the
competition data is confidential, but both are required deliverables, so they are
packaged from disk here.

Usage: python make_zip.py "MyTeam"
"""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SKIP_DIRS = {"__pycache__", ".ipynb_checkpoints", "catboost_info"}
# Row-level training labels are working files, not deliverables.
SKIP_FILES = {"validation_task1_rows.csv", ".gitignore", "make_zip.py"}


def main(team: str) -> None:
    base = f"{team}_Datathon"
    out = ROOT.parent / f"{base}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(ROOT.rglob("*")):
            rel = p.relative_to(ROOT)
            if p.is_dir() or SKIP_DIRS & set(rel.parts) or p.name in SKIP_FILES:
                continue
            name = rel.as_posix()
            if name == "TeamName_FinalNotebook.ipynb":
                name = f"{team}_FinalNotebook.ipynb"
            z.write(p, f"{base}/{name}")
    print(f"wrote {out}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
