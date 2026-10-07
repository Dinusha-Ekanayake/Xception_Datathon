# AI tool disclosure

## TO BE COMPLETED BY THE TEAM BEFORE SUBMISSION

> **This section is unfinished on purpose.** Only the team can state what each member did. Fill it in honestly, delete any line below that is not true, then delete this notice. Do not submit the package with placeholders.

**Team contributions**

| Team member | Contribution | AI-assisted? (yes / partly / no) |
|---|---|---|
| _name_ | _to be completed by the team_ | _to be completed_ |
| _name_ | _to be completed by the team_ | _to be completed_ |
| _name_ | _to be completed by the team_ | _to be completed_ |

**Decisions taken by the team.** The AI assistant proposed alternatives with validation evidence; the team chose between them. Keep only the lines that are true, and name who decided:
- the Task 1 service label `leave_outlet_time − max(arrival_time, window_open_time)`, rather than `leave − arrival` (`docs/data_preprocessing.md`): _decided by_
- using `road_conditions` as the day's realised disruption, disclosing it, and shipping the no-road-conditions fallback (`docs/road_conditions_note.md`): _decided by_
- the Task 2B priority order, in particular that no order deferred yesterday is deferred again, at a cost of 2 chilled orders (`docs/task2b_policy.md`): _decided by_
- the recommendation to release reefers VEH004 and VEH005 from the workshop: _decided by_
- which of the competing pipelines to keep for Task 1, Task 2A and Task 2B, and the Task 1 blend weights: _decided by_
- the scope of the deliverables and the demo video: _decided by_

**What the team verified independently** (for example: re-running `train.py` and the notebook, reading the label logic, reviewing the policy text): _to be completed by the team_. Already done: the organisers' `check_allocation.py` was run on `submissions/submission_task2b.csv` and reports `FEASIBILITY: PASSED - every rule satisfied.`

**Work done without AI assistance** (for example: problem framing, the demo video, decisions between alternatives): _to be completed by the team_

**Prompts and instructions given to the AI tool (summary):** _to be completed by the team_

**Data terms.** Read the "Data confidentiality" paragraph below and confirm with the organisers (tech-triathlon@rootcode.io) that this use of an AI coding assistant is acceptable under the competition's data terms: _confirmed by / date, to be completed by the team_

---

## How the AI tool was used

This solution was developed with **Claude Code**, Anthropic's agentic coding assistant, working under the team's direction. The assistant wrote the Python code (data preparation, label construction, feature engineering, models, validation, optimisation), ran the experiments, and drafted the documentation. The work was organised as follows.

1. **First exploration: two agents and a coordinator.**
   - Agent A, accuracy-first: gradient-boosted ensembles (LightGBM, XGBoost, CatBoost), a route simulator and a CP-SAT allocation model.
   - Agent B, mechanism-first: worked out how the synthetic data was generated (label evidence, travel and service mechanisms), and built the Monte-Carlo route simulator, a Tweedie GLM demand model and an allocation model with its own rule checker.
   - A coordinator agent ran independent proposals, then a cross-critique in which each agent re-ran the other's code on identical folds, then convergence on one package. The Task 1 pipeline, the Task 2B solver and the Task 2B policy of this package come from that exploration.
2. **Second exploration.** A separate AI-assisted session built a full alternative solution in a single notebook. Its Task 2A demand model (order schedule × expected volume per order, with the recovery of never-run orders from `delivery_id` gaps) originated there.
3. **Selection by a like-for-like backtest.** The two Task 2A models were refitted on identical hold-outs (25 forecast origins, 10 weeks each) and scored with the same formulas. The model from the second exploration was more accurate at every origin, so it became the final Task 2A model; the earlier model is kept in the code as the benchmark (`src/task2a_benchmark.py`), and `python validate.py --task 2a` repeats the comparison. Task 1 was compared the same way on identical validation rows; the first exploration's pipeline was kept. For Task 2B the first exploration's plan was kept because it serves the same number of orders with more chilled volume.
4. **Independent review agents.** Separate AI review agents audited both candidate packages before the merge: they re-derived the labels from the raw files, re-ran training and validation, re-implemented the seven Task 2B rules independently, and checked the documents against the files. Their findings (for example an overstated reproducibility claim and a non-comparable Task 2A headline metric) were corrected in this package.
5. **Final package.** The assistant merged the selected parts into this package and moved the Task 2A model from the notebook into `src/task2a_demand.py`.
6. **Data-discovery review.** A further AI review agent re-examined the raw data and the merged package. Three changes followed, each made by the assistant and each checked by a test stated in advance: a Task 1 feature for the two days after a payday (kept after a before/after validation; the overall gain is small and the benefit is on the days after a payday), a Task 2B rule that an ambient vehicle runs only one Fresh trip together with a timeline that counts the drive back to the depot, and corrections to statements in the preprocessing document. All models, submissions, validation outputs and notebook outputs were then regenerated.
7. **Final review.** Five further AI review agents checked the package (preprocessing, features, training and solver, metrics, deliverables) and recomputed the reported numbers. Their findings led to wording corrections, small code hardening that changes no output, and uncertainty estimates in the experiments notebook; the prediction and allocation files were confirmed byte-identical before and after.

Every modelling choice in the package is backed by validation results produced by the code in this package (`validate.py`, `notebooks/Xception_Experiments.ipynb`).

## Compliance

- **No pre-trained models.** Every model is trained from scratch on the supplied data.
- **No AutoML or low-code tools.** Models, features and hyperparameters are written explicitly in code.
- **Not a fully automated end-to-end modelling tool.** The AI assistant is a general coding assistant. It wrote code that the team directed and reviewed; every model, feature and allocation rule is explicit code in this package, and the choices between alternatives are listed under "Decisions taken by the team" above.
- **No proprietary APIs are used for modelling or preprocessing.** The AI assistant was a development tool. It is not part of any model or of the inference pipeline, and the package makes no network call.
- **Data confidentiality.** The pipeline itself sends no data anywhere. However, development ran in Claude Code sessions, one of them cloud-hosted: the data files were placed in the sessions' working folders, and the file contents the agents read (code, outputs and data samples) were processed by the assistant's service. The raw data files are not included in this package. They are tracked in the team's private source repository, which is hosted on GitHub. The team should confirm this is acceptable under the competition's data terms before submitting.
