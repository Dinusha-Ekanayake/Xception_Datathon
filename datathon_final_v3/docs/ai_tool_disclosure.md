# AI tool disclosure

## 1. Team statement (to be completed by the team before submission)

> **This section is incomplete.** Only the team can state what each member did. Complete every item below accurately, then delete this notice. The package must not be submitted with the placeholders in place.

**Decisions and direction by the team** (for example: problem framing, the choice between alternative models, the Task 2B priorities, what to disclose): _to be completed by the team_

**Team contributions**

| Team member | Contribution | AI-assisted (yes / partly / no) |
|---|---|---|
| _name_ | _to be completed by the team_ | _to be completed_ |
| _name_ | _to be completed by the team_ | _to be completed_ |
| _name_ | _to be completed by the team_ | _to be completed_ |

**Verified independently by team members** (for example: re-running `train.py` and the notebook, reading the label logic, reviewing the policy text): _to be completed by the team, with the name of the member for each item_. The organisers' `check_allocation.py` was run on `submissions/submission_task2b.csv` during the final improvement pass (section 4, item 7) and reports `FEASIBILITY: PASSED - every rule satisfied.`; a team member should repeat the run and record it here.

**Work done without AI assistance** (for example: the demo video, decisions between alternatives): _to be completed by the team_

**Prompts and instructions given to the AI tool (summary):** _to be completed by the team_

**Other AI tools used, if any, and for what:** _to be completed by the team_

**Data terms.** Read the data-handling statement in section 3 and confirm with the organisers that this use of an AI coding assistant is acceptable under the competition's data terms: _confirmed by / date, to be completed by the team_

## 2. Tool, purpose and extent

| Item | Statement |
|---|---|
| Tool | **Claude Code**, Anthropic's agentic coding assistant, working under the team's direction. |
| Purpose | Writing the Python code (data preparation, label construction, feature engineering, models, validation, optimisation), running the experiments, reviewing the results, and drafting the documentation, notebook text and diagrams. |
| Extent | The assistant wrote the code and drafted the documents in this package. The parts done by team members without AI assistance are listed in section 1. |
| Evidence for choices | Every modelling choice is backed by validation results produced by the code in this package (`validate.py`, `notebooks/Xception_Experiments.ipynb`). |

## 3. Compliance and data handling

- **No pre-trained models.** Every model is trained from scratch on the supplied data.
- **No proprietary API in modelling or preprocessing.** The AI assistant was a development tool. It is not part of any model or of the inference pipeline, and the package makes no network call.
- **No AutoML or low-code tool.** Models, features and hyperparameters are written explicitly in code.
- **Data handling.** The pipeline itself sends no data anywhere. However, development ran in Claude Code sessions, one of them cloud-hosted: the data files were placed in the sessions' working folders, and the file contents the agents read (code, outputs and data samples) were processed by the assistant's service. The raw data files are not included in this package. They are tracked in the team's private source repository, which is hosted on GitHub. The team should confirm this is acceptable under the competition's data terms before submitting.

## 4. Development record

The work was done by AI agents in stages.

1. **First exploration.** Two agents worked independently under a coordinator agent. One built gradient-boosted ensembles with a route simulator and a CP-SAT allocation model; the other derived how the data was generated and built the Monte-Carlo route simulator, a Tweedie GLM demand model and an allocation model with its own rule checker. Each then re-ran the other's code on identical folds. The Task 1 pipeline, the Task 2B solver and the Task 2B policy of this package come from that exploration.
2. **Alternative solution and model selection.** A separate AI-assisted session built an alternative solution in one notebook. Its Task 2A demand model (order schedule × expected volume per order, with the inference of never-run orders from `delivery_id` gaps) was selected after both Task 2A models were refitted on identical hold-outs (25 forecast origins, 10 weeks each) and it was more accurate at every origin; the other model is kept as the benchmark model in `src/task2a_benchmark.py`. Task 1 was compared in the same way on identical validation rows and the first exploration's pipeline was kept. For Task 2B the first exploration's plan was kept because it serves the same number of orders with more chilled volume.
3. **Independent audit.** AI review agents audited the candidate packages: they re-derived the labels from the raw files, re-ran training and validation, re-implemented the 7 Task 2B rules, and checked the documents against the files. Their findings, including an overstated reproducibility claim and a non-comparable Task 2A metric, were corrected.
4. **Merge.** The assistant merged the selected parts into this package and moved the Task 2A model from the notebook into `src/task2a_demand.py`.
5. **Data review.** A further AI review of the raw data led to three changes, each checked by a test stated in advance: a Task 1 feature for the two days after a payday (kept after a before-and-after validation; the overall gain is small and the benefit is on the days after a payday); a Task 2B rule that an ambient vehicle runs one Fresh trip, together with a timeline that counts the drive back to the depot; and corrections to the preprocessing document. All models, submissions, validation outputs and notebook outputs were then regenerated.
6. **Final checks and documentation.** Five further AI review agents checked the package and recomputed the reported numbers. This led to wording corrections, code hardening that changes no output, and uncertainty estimates; the prediction and allocation files were confirmed byte-identical before and after. In a final documentation stage, AI agents extended the notebooks' explanations and evaluation sections, restructured these documents and redrew the architecture diagrams, without changing any model or prediction.
7. **Final improvement pass (2026-10-07 to 2026-10-08).** The assistant reviewed every source file, ran the organisers' `check_allocation.py`, and tested further changes against validation gates stated in advance (`docs/data_preprocessing.md`, section 5). Two were kept: a final Task 2B stage that picks, among the 20 equally good reefer plans, the one with the fewest late arrivals (4 to 3), and recency weighting of the Fresh chilled volume regression in Task 2A (chilled WAPE 2.17% to 2.12%). Eight were rejected (four for Task 1, four for Task 2A). The package was then rebuilt end to end on one Linux machine, and the trip sheet and the PDF copies of the documents were regenerated (`models/retrain_comparison_log.txt`).
