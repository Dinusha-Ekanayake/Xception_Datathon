# Audit of the final Datathon package (`/home/user/Temp/datathon/`), by Agent A

**Method.**
- I copied the package to `work/agent_a/pkg_copy/`. The original was not touched.
- Fresh training run: `DATA_DIR=... MODELS_DIR=fresh_models SUB_DIR=fresh_subs python train.py`.
- Notebook: executed with `jupyter nbconvert --execute` into `nb_executed.ipynb`.
- The copy was scored with both checkers and the indicative timeline check. I re-derived every numeric claim in the docs from code outputs and independent CP-SAT solves (`audit_2b_claims.py`).

## Verdict
The package is technically sound and reproducible. There are **no code or submission defects.** The one blocker is team paperwork and a compliance decision. There are 5 should-fix items (deliverable presentation) and 6 nits (doc numbers and wording).

## What passed (evidence)

**1. Reproducibility**
- `train.py` completed in 9.3 minutes.
- Every regenerated output is **byte-identical** to `datathon/`: `submission_task1/2a/2b.csv`, `task1_components.csv`, `fallback_task1_no_road_conditions.csv` and `models/task2b_trips.csv` (`cmp`).
- The notebook executes cleanly: 0 error cells, 6.4 minutes.
- The notebook's final cell loads the saved models (`A`, `B`, `blend`, `t2a`). It prints the Task 1 inputs (2 routes) and predictions, and the Task 2A inputs and predictions. Inference matches the submission files with max |diff| 0.0000.
- The live 2B solve reports "identical to saved submission: True".

**2. Submission format**
- All three files have the exact template columns, IDs and row order: 5014, 60 and 85 rows.
- There are no NaNs.
- Task 1: P(late) lies in [0.0011, 0.9989] and service time in [5.73, 144.42].
- Task 2A: chilled = 0 for Style/Tech, chilled ≤ total everywhere, and no negative values.
- Task 2B: 77 served / 8 deferred. Deferred rows have blank vehicle and trip; served rows have `trip_id` ∈ {1, 2}.
- **Every checker reports FEASIBLE:** `datathon/check_allocation.py` ("all 7 rules pass"), my `t2b.check` (0 errors; 27 trips, 14 vehicles) and B's `check_2b.py`.
- The indicative 03:30 timeline shows 0 late stops.
- The deferred set equals the agreed plan: S1-021, 056, 064, 067, 071, 073, 075, 078.

**3. Correctness**
- **Labels.** `src/data.py::construct_labels`, `features_a.py` and `features_b.py` all implement `service = leave − max(arrival, open)` and `late = arrival > close`, strict.
- **No leakage.**
  - Inference (`src/inference.py`) builds features from the test orders and legs only. The A and B feature sets contain no actual-time column.
  - Actual times are used only for labels, the travel-noise pools and the start-delay pools, all fitted on training rows.
  - The validation folds in `validate.py` are strictly time-ordered: train `date < a`, evaluate `a ≤ date ≤ b`.
  - Task 2A fits only on `widx < origin`.
- **Blend.** `config.py` sets `W_A_LATE = 0.4` and `W_A_SVC = 0.3`, matching `DECISIONS.md`. From `task1_components.csv`, `submission = 0.3·A_svc + 0.7·B_svc` and `clip(0.4·A_late + 0.6·B_late)` are reproduced exactly (max err 0).
- **A-side port fidelity.** The `A_svc` and `A_late` components are **identical** to my own `submission_task1_Aonly.csv`: max |diff| 0.000 for both.
- **B side.** It differs from the old `agent_b/submission_task1.csv` (service max diff 6.37, mean 0.25; late mean diff 0.007). This is expected: the packaged B is the refit, validated pipeline. Its validation matches B's reported numbers (0.1526 / 0.1299).

**4. Rules**
- No pre-trained models.
- No AutoML imports (no optuna, flaml, autogluon, h2o or pycaret).
- No network calls.
- `requirements.txt` pins exactly the installed versions.

**Numeric claims re-derived and correct**
- Task 1:
  - `validation_task1.csv`: final 0.1516 / 0.1290, MAE 3.56 / 3.73.
  - No-road-conditions fallback: 0.2385 / 0.1664, AUC 0.943 / 0.959.
- Task 2A (from `validation_task2a.csv`): 17 origins; total 4.15%, chilled 4.39%; festival weeks 5.17% / 4.52%; recent-8-weeks baseline 7.9%.
- Task 2B:
  - Van-only chilled weight: 1,095.7 kg.
  - The ambient order of every one of the 7 outlets with a deferred chilled order is served, and 5 of those 7 have days_since = 1.
  - Adding VEH004 → 24/26 chilled orders served, max 171.24 m³. Adding VEH004 + VEH005 → 26/26, 181.63 m³ (exact CP-SAT).
  - 10 of the 24 available ambient vehicles are used.

## Findings

| # | Class | File | Finding | Fix |
|---|---|---|---|---|
| 1 | **BLOCKER** | `datathon/docs/ai_tool_disclosure.md` | The "Team contributions" section is still placeholders (`_name_`, `_..._`). The same file states that data samples were processed by a cloud AI service. The booklet says the data "must not be ... transmitted in any form ... to any third party". | The team must fill in the table honestly. The team must also decide, and if needed confirm with the organisers, how the confidentiality disclosure is worded. This cannot be fixed in code. |
| 2 | SHOULD-FIX | `datathon/TeamName_FinalNotebook.ipynb` (+ zip name) | The file name still has the `TeamName` placeholder. | Rename to `<Team>_FinalNotebook.ipynb` and zip as `<Team>_Datathon.zip`. Update the README commands. |
| 3 | SHOULD-FIX | Notebook cell 1 (`RETRAIN_TASK1 = False`) and cell 13 | Task 1 training is not executed inside the notebook; it loads the models `train.py` saved. Only a B-side single-fold refit runs live. The booklet asks to "retain the cells used for ... training". | Set `RETRAIN_TASK1 = True` for the final executed copy. Measured cost: Task 1 takes about 3.8 min in `train.py` (17:49:39 → 17:53:24). The cell comment's "15–20 min" is wrong. |
| 4 | SHOULD-FIX | `datathon/.gitignore` | Ignores `models/` and `submissions/`. Both are required deliverables ("save your final model files alongside the notebook"). If the package is shared through git, they will be missing. | Remove those two lines, or make sure the zip is built from the working tree, not a git export. |
| 5 | SHOULD-FIX | `datathon/docs/architecture.md` | The diagrams exist only as Mermaid source. A judge's viewer (a zip opened locally, or GitHub without rendering) may show raw text. | Export `docs/architecture.png` or `.svg` (for example with mermaid-cli) and embed or link it next to the source. |
| 6 | SHOULD-FIX | `datathon/docs/task2b_policy.md` | About 880 words plus 4 tables, against the booklet's "approximately one page or less". | Keep the result line, the binding-resource table, the priority list and the deferral table. Move the relaxation table and the "expedite reefers" table to an appendix, or cut them to 2 lines. |
| 7 | NIT | `docs/DECISIONS.md` (Task 1 table) | The baseline service MAE reads "7.05 / 6.47". In the table's fold order (same-season / last-6-weeks) it should be **6.47 / 7.09**; 7.05 was B's old F1. The A column "0.1535 / 0.1309" differs from the packaged re-run (0.1536 / 0.1302). | Update the numbers from `models/validation_task1.csv`. |
| 8 | NIT | `docs/DECISIONS.md` (road_conditions paragraph) | The fallback cost is written "0.166 / 0.239", the reverse of the fold order used everywhere else. | Write "0.239 / 0.166 (same season / last 6 weeks)". |
| 9 | NIT | `README.md`, `docs/DECISIONS.md` | The blend weights were chosen on the same two folds that report the final score. The gain over B alone (about 0.001 LL, 0.015 MAE) is therefore mildly optimistic. | Add one sentence saying the weights were chosen on one fold and checked on the other, and that the gain is small. |
| 10 | NIT | `docs/task2b_policy.md`, `README.md` | "Minimise trips, then vehicles" is not proven for the ambient subproblem. Those stages end FEASIBLE, not OPTIMAL, in `models/task2b_solution_info.json` (trips 19, vehicles 10). | Word it as "fewest trips/vehicles found within the solver budget". Every served/deferred decision is proven optimal. |
| 11 | NIT | `models/validation_task1.csv` | Rows labelled "A simulator P(late) only (svc = A final)" reuse A-final service MAE, which is confusing next to "A final". | Rename to "A simulator only (late); service column = A final". |
| 12 | NIT | `docs/DECISIONS.md` (2A) | On the mirror origin (2025-03-31) the final chilled WAPE is 5.52%, slightly worse than B's GLM chilled alone (5.24%). It is better overall (4.39% vs 4.54%). | Optionally mention it for full transparency. No change to the recipe. |

**No code changes are required for correctness.** Items 1–6 are presentation and compliance work before the zip is built.
