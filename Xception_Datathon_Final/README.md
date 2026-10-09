# Team Xception: Tech-Triathlon 2026 Datathon (Waypoint Group)

This folder is our Datathon submission. It predicts the service time and the lateness of every planned delivery (Task 1), forecasts the weekly order volume per depot and brand for 10 weeks (Task 2A), and allocates the Peliyagoda fleet on a peak day under a written policy (Task 2B). Every model is trained from the supplied CSV files. No pre-trained model, no external API and no automated modelling tool is used. The raw data is confidential and is not included.

## Deliverables

| Deliverable (Challenge Booklet) | File |
|---|---|
| Final notebook | `Xception_FinalNotebook.ipynb`: cleaning, label construction, preprocessing, training and evaluation for each task; the last cell loads the saved models and prints inputs and predictions for Task 1 and Task 2A |
| Model files | `models/task1_parallel_model.joblib` (Task 1), `models/task2a_model.joblib` (Task 2A). Task 2B has no trained model |
| Prediction files | `submissions/submission_task1.csv`, `submissions/submission_task2a.csv` |
| Peak day allocation and policy | `submissions/submission_task2b.csv`, `docs/task2b_policy.md` (one page, also as PDF), `docs/task2b_trip_sheet.md`, `docs/task2b_appendix.md` |
| Architecture diagrams | `docs/architecture.md`, which shows the five diagrams and the proposed deployment of all three tasks. The image files are `docs/architecture_diagrams/task1_architecture.png`, `docs/architecture_diagrams/task2a_highlevel_architecture.png`, `docs/architecture_diagrams/task2a_technical_flow_diagram.png`, `docs/architecture_diagrams/task2b_highlevel_architecture.png` and `docs/architecture_diagrams/task2b_technical_flow_diagram.png`. The Task 1 deployment in detail is in `docs/deployment.md` |
| Data preprocessing document | `docs/data_preprocessing.md` |
| AI tool disclosure | `docs/Xception_Datathon_AIdisclosure.pdf` |
| Demo video | Unlisted YouTube link, submitted with the form |

## What is where

| Kind | Location | Contents |
|---|---|---|
| **Final deliverables** | `Xception_FinalNotebook.ipynb` | the final notebook |
| | `models/` | the two saved model files, nothing else |
| | `submissions/` | the three submission files |
| | `docs/` | architecture diagrams, preprocessing document, AI tool disclosure, Task 2B policy with its appendix, trip sheet and solution records |
| **Experiments and supporting material** | `notebooks/` | exploration and experiment notebooks; not needed to run the final notebook |
| | `task1_earlier_results/` | saved results of our earlier Task 1 models, read by the comparison in part 1, section 8 |
| **Code the final notebook imports** | `mc_task1.py`, `parallel_model.py` | Task 1 |
| | `task2a_demand.py`, `task2a_candidates.py`, `task2a_benchmark.py` | Task 2A |
| | `src/` | Task 2B solver, rule checker and bounds analysis |

## The models

| Task | Model | Result on data not used for fitting |
|---|---|---|
| 1. Service time and P(late) | Hybrid Monte Carlo and LightGBM ensemble: a route simulator that carries delays from stop to stop, blended with LightGBM | Six-week holdout: service time error 3.72 minutes; 94.5% of late or on-time calls correct |
| 2A. Weekly demand | Bottom-up order regression: every expected order x its expected size from a linear regression on the calendar | Rolling forecast starts: about 3% error on total volume, about 2 to 2.7% on chilled volume |
| 2B. Peak day allocation | Exact optimisation (CP-SAT) with the seven rules as hard constraints and goals solved in order of priority | 77 of 85 orders served; no plan can serve more than 79; all seven rules pass in both checkers |

## Notebooks

| Notebook | Contents |
|---|---|
| `Xception_FinalNotebook.ipynb` | The finalised approach, step by step. Part 1: Task 1. Part 2: Task 2A. Part 3: Task 2B. Part 4: final inference cell |
| `notebooks/Xception_EDA.ipynb` | Exploratory analysis of all files: table previews, integrity checks, distributions, feature dictionary |
| `notebooks/Xception_Experiments.ipynb` | Experiments of our first approach to Task 1 (a three-library blend of two pipelines), which is the alternative the Task 1 comparison refers to, with hypothesis tests and robustness checks |
| `notebooks/Xception_Task2A_ModelSelection.ipynb` | Task 2A: eleven forecasting approaches compared on the same weeks, tests, residual analysis, cost |
| `notebooks/Xception_Task2B_Alternatives.ipynb` | Task 2B: alternative allocations and what each choice costs |

Each notebook is also saved as an HTML file with the same name beside it (`Xception_FinalNotebook.html`, and one HTML file per notebook in `notebooks/`). The HTML files open in a browser and show every cell with its outputs, so the notebooks can be read without running anything.

## How to run

Python 3.12 with the packages in `requirements.txt`. Parts 2 to 4 were run with exactly these versions. Part 1 was run by its author on Python 3.9 with LightGBM 4.6.0; its saved model loads under the versions of `requirements.txt` and reproduces the submitted Task 1 file. Put the competition data in `data/` inside this folder or one level above it (the folder that holds `General Data`, `Training Data`, `Test Data`, `Submission Templates`).

```
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 Xception_FinalNotebook.ipynb
python -m src.task2b_checker submissions/submission_task2b.csv
```

The last cell of the final notebook needs only the files in `models/` and the test inputs: it loads both models, predicts, and compares the predictions with the two submission files.

## Notes on reproducibility

- **How the final notebook was produced.** Part 1 (Task 1) was executed by the team member who built that model, on their machine. Parts 2 to 4 were executed in a second session. The notebook keeps the outputs of both runs.
- **Self-contained.** The notebook needs only this folder and the competition data. The comparison in part 1, section 8 reads the saved results of our earlier Task 1 models from `task1_earlier_results/` (`significance_rows.csv`, `comparison_practical.csv`, `task1_mc_model.joblib`). The Task 1 model code is in `mc_task1.py` and `parallel_model.py`.
- **Supporting notebooks** are included as executed. `Xception_EDA.ipynb` and `Xception_Experiments.ipynb` belong to our first Task 1 approach; a note at the top of each says that "final" in them means the model of that approach. The submitted Task 1 model is the one in the final notebook.
- **Task 2B.** The allocation file was produced by `src/task2b.py`; the final notebook checks it and does not solve it again.
