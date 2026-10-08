# Xception: Tech-Triathlon 2026 Datathon

Team Xception's work for the Datathon phase of Tech-Triathlon 2026 (RootCode). The client in the brief is Waypoint Group, a fictional Sri Lankan retailer with three brands (Fresh, Style, Tech), 120 outlets, 60 vehicles and two depots (Peliyagoda and Kandy).

This README describes the repository. The README inside the submission package (`datathon_final_v2/README.md`) is the one written for the judges.

## The three tasks

| Task | Output | Approach |
|---|---|---|
| 1 | Service time (minutes) and probability of late arrival for each planned delivery | Monte-Carlo route simulator combined with gradient-boosted trees; labels constructed from route records |
| 2A | Total and chilled order volume per depot and brand for 10 weeks | Order schedule from the calendar multiplied by a regression for volume per order |
| 2B | Served or deferred, vehicle and trip for each order on a peak day, with a written policy | Lexicographic optimisation (OR-Tools CP-SAT) under the seven feasibility rules |

## Results

Validation figures from the final package (`datathon_final_v2/models/validation_*.csv`). The organisers score the submissions against labels the team does not have, with a metric that is not disclosed.

| Task | Measure | Result | Reference |
|---|---|---|---|
| 1, lateness | Log-loss, same-season fold / last six weeks | 0.151 / 0.128 | Base rate 0.523 / 0.408 |
| 1, lateness | AUC | 0.979 / 0.978 | LightGBM without the simulator: log-loss 0.161 / 0.137 |
| 1, service time | MAE, minutes | 3.56 / 3.72 | Planning allowance 6.47 / 7.09 |
| 2A, total volume | Pooled WAPE, 25 forecast origins | 3.05% | Other methods 6.99% to 8.56% |
| 2A, chilled volume | Pooled WAPE | 2.12% | Benchmark model 4.23% |
| 2B | Orders served | 77 of 85 | 79 is the maximum under the rules alone; organisers' `check_allocation.py`: PASSED |

Main finding across the tasks: 1,911 of the 1,956 orders not dispatched on their order date are chilled orders at Peliyagoda, and the same resource, refrigerated vehicles at Peliyagoda, limits the peak day. Releasing the two reefer trucks held in the workshop serves every chilled order in the scenario.

## Repository layout

| Path | Contents |
|---|---|
| `datathon_final_v2/` | **The submission package.** Final notebook, two supporting notebooks, source code, saved models, the three submission files, documents and diagrams |
| `datathon_final/` | Previous version of the package, kept unchanged for reference |
| `datathon_Tharusha/`, `datathon-Dinusha/` | The two original team solutions the final package was assembled from |
| `demo_video/` | Draft demo video, slides, narration script and the scripts that render them |
| `data/` | Competition data: general tables, training data, test inputs, submission templates |
| `competition_docs/` | Challenge Booklet and kickoff session notes |
| `docs/` | Earlier design notes |
| `work/` | Earlier exploration scripts and notes |
| `TEAM_TODO_before_submission.md` | Actions the team must complete before uploading |

## How the final package was assembled

Both original solutions were evaluated on identical validation data, and each task was taken from the stronger one.

| Part | Source | Reason |
|---|---|---|
| Task 1 | `datathon_Tharusha` | Marginally better on the same validation rows |
| Task 2A | `datathon-Dinusha` | Better at all 25 forecast origins (total WAPE 3.06% against 3.76%) |
| Task 2B | `datathon_Tharusha` | Same number of orders served with more chilled volume, proven optimal under the stated rules |

`datathon_final_v2` then added: data-quality checks, exploratory analysis, a leakage audit, a full set of validation metrics, error analysis, comparison models, an outlier analysis, a restructured policy with a trip sheet, and three architecture diagrams.

The final improvement pass (2026-10-07 to 2026-10-08) then added two validated changes to `datathon_final_v2`: a Task 2B stage that picks, among the 20 equally good reefer plans, the one with the fewest late arrivals (4 to 3), and recency weighting of the Fresh chilled demand regression (chilled WAPE 2.17% to 2.12%). Eight other changes were tested and rejected (`datathon_final_v2/docs/data_preprocessing.md`, section 5). The package was rebuilt end to end on one Linux machine. `datathon_final` keeps the earlier files.

## Running the package

```bash
cd datathon_final_v2
python -m venv .venv
.venv\Scripts\activate            # Windows; on Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt   # Python 3.12
python train.py                   # trains all models and writes the three submission files
python validate.py --task 1       # Task 1 validation on two time folds
python validate.py --task 2a      # Task 2A rolling-origin backtest
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 Xception_FinalNotebook.ipynb
```

The code looks for the data in `data/` inside or next to the package, or in the folder named by the `DATA_DIR` environment variable. On the build machine (Linux, 8 threads) `train.py` takes about 9 minutes and the final notebook about 9 minutes. Further details are in `datathon_final_v2/README.md`.

## Submission

The Datathon is submitted as one zip named `Xception_Datathon.zip`, built from `datathon_final_v2`, plus an unlisted YouTube link for the demo video. Deadline: Friday 9 October 2026, 11:59 PM Sri Lanka time.

The remaining actions are listed in `TEAM_TODO_before_submission.md`.

## Branches

| Branch | Purpose |
|---|---|
| `main` | Current state |
| `dev` | Working branch |
| `backup/*` | Dated snapshots |

## Data

The competition data is confidential under the competition terms and is for use in this competition only. This repository is private and must remain so.
