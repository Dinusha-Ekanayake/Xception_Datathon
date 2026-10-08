# Xception: Tech-Triathlon 2026 Datathon

Team Xception's work for the Datathon phase of Tech-Triathlon 2026 (RootCode). The client in the brief is Waypoint Group, a fictional Sri Lankan retailer with three brands (Fresh, Style, Tech), 120 outlets, 60 vehicles and two depots (Peliyagoda and Kandy).

This README describes the repository. The README inside the submission package (`datathon_final_v4/README.md`) is the one written for the judges.

## The three tasks

| Task | Output | Approach |
|---|---|---|
| 1 | Service time (minutes) and probability of late arrival for each planned delivery | Monte Carlo route simulator combined with gradient boosted trees; labels constructed from route records |
| 2A | Total and chilled order volume per depot and brand for 10 weeks | Order schedule from the calendar multiplied by a regression for volume per order |
| 2B | Served or deferred, vehicle and trip for each order on a peak day, with a written policy | Lexicographic optimisation (OR-Tools CP-SAT) under the seven feasibility rules |

## Results

Validation figures from the final package (`datathon_final_v4/models/validation_*.csv`). The organisers score the submissions against labels the team does not have, with a metric that is not disclosed.

| Task | Measure | Result | Reference |
|---|---|---|---|
| 1, lateness | Log loss, same season fold / last six weeks | 0.151 / 0.128 | Base rate 0.523 / 0.408 |
| 1, lateness | AUC | 0.979 / 0.978 | LightGBM without the simulator: log loss 0.161 / 0.137 |
| 1, service time | MAE, minutes | 3.55 / 3.72 | Planning allowance 6.47 / 7.09 |
| 2A, total volume | Pooled WAPE, 25 forecast origins | 3.05% | Other methods 6.99% to 8.56% |
| 2A, chilled volume | Pooled WAPE | 2.12% | Benchmark model 4.23% |
| 2B | Orders served | 77 of 85 | 79 is the maximum under the rules alone; all 7 rules pass in the organisers' `check_allocation.py` |

Main finding across the tasks: 1,911 of the 1,956 orders not dispatched on their order date are chilled orders at Peliyagoda, and the same resource, refrigerated vehicles at Peliyagoda, limits the peak day. Releasing the two reefer trucks held in the workshop serves every chilled order in the scenario.

## Repository layout

| Path | Contents |
|---|---|
| `datathon_final_v4/` | **The submission package.** Final notebook, two supporting notebooks, source code, saved models, the three submission files, documents and diagrams |
| `datathon_final_v3/`, `datathon_final_v2/`, `datathon_final/` | Earlier versions of the package, kept unchanged for reference (`datathon_final_v3` is version 3.1, the fallback) |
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

`datathon_final_v2` then added: data quality checks, exploratory analysis, a leakage audit, a full set of validation metrics, error analysis, comparison models, an outlier analysis, a restructured policy with a trip sheet, and three architecture diagrams. The three submission files are identical in `datathon_final` and `datathon_final_v2`.

`datathon_final_v3` is a complete rebuild on one Windows machine with two validated changes: a final Task 2B stage that selects, among the 20 reefer plans tied on every allocation goal, the one with the fewest late arrivals on the indicative timeline (3 instead of 4; served and deferred orders unchanged), and recency weighting of the Fresh chilled volume regression in Task 2A (chilled WAPE 2.17% to 2.12%). Its Task 1 predictions are byte-identical to those of `datathon_final_v2`; the Task 2A and Task 2B files differ because of the two changes. Eight further changes were re-run and not adopted (`python -m src.final_checks`). Differences between operating systems are described in `datathon_final_v4/README.md`.

`datathon_final_v4` is the submitted package. It has the models and the three submission files of `datathon_final_v3` unchanged, and adds: robustness checks of the validation claims with a validation window used for no model decision, formal hypothesis tests, a command that rebuilds the submitted files from the saved models (`python -m src.inference --check`), standard pickle copies of the models, further exploratory sections, and a final notebook that shows the first rows of the data, the model source and plain definitions of the metrics.

## Running the package

```bash
cd datathon_final_v4
python -m venv .venv
.venv\Scripts\activate            # Windows; on Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt   # Python 3.12
python train.py                   # trains all models and writes the three submission files
python validate.py --task 1       # Task 1 validation on two time folds
python validate.py --task 2a      # Task 2A rolling origin backtest
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 Xception_FinalNotebook.ipynb
```

The code looks for the data in `data/` inside or next to the package, or in the folder named by the `DATA_DIR` environment variable. Run times depend on the machine: `train.py` took 39 minutes and the final notebook 28 to 112 minutes on the Windows build laptop, against 9 minutes each on an 8-thread Linux laptop. Further details are in `datathon_final_v4/README.md`.

## Submission

The Datathon is submitted as one zip named `Xception_Datathon.zip`, built from `datathon_final_v4`, plus an unlisted YouTube link for the demo video. Deadline: Friday 9 October 2026, 11:59 PM Sri Lanka time.

The remaining actions are listed in `TEAM_TODO_before_submission.md`.

## Branches

| Branch | Purpose |
|---|---|
| `main` | Current state |
| `dev` | Working branch |
| `backup/*` | Dated snapshots |

## Data

The competition data is confidential under the competition terms and is for use in this competition only. This repository is private and must remain so.
