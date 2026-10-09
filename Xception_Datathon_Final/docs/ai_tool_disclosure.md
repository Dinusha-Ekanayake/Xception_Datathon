# AI tool disclosure

The Challenge Booklet asks which work was AI-assisted, which was not, and how the tools were used. Section 1 answers the three questions; the later sections give the detail.

**Note for this package.** Sections 2 to 6 were written on 8 October 2026 for the package as it stood then, and they remain the record of how that work was done. On 9 October the Task 1 and Task 2A parts were replaced and the final notebook was rebuilt; section 7 describes those changes and how AI tools were used in them. Where sections 2 to 6 name files of the earlier package (for example `src/inference.py` or `models/validation_*.csv`), those files belong to that earlier package and to the supporting notebooks `notebooks/Xception_EDA.ipynb` and `notebooks/Xception_Experiments.ipynb`.

## 1. Summary

| Question | Answer |
|---|---|
| Which work was AI-assisted? | All Python code in this package (data preparation, label construction, features, models, validation, the Task 2B optimisation and its rule checker), the running of the experiments, and the drafting of the notebooks' text, the documents, the diagrams, and the slides and narration script of the demo video. |
| Which work was not? | The direction of the work and the decisions in section 2: which candidate solution each task comes from, what the notebook must show, which changes were adopted or rejected, the Task 2B priority order that was submitted, and what the package states as limitations. Also the team's reading of the notebooks and documents, the corrections that followed from it, the recording of the demo video narration, and the submission. |
| How were the tools used? | As a coding assistant directed step by step by team members. The assistant proposed and implemented; every modelling choice was accepted or rejected on a validation result produced by code in this package, under a rule fixed before the run (section 4). |

The assistant wrote the code; the team did not write the models by hand. Team members can explain the label construction, the route simulator, the demand model and the Task 2B trade-off, and the package is built so that each reported figure can be traced to a printed output or a saved file.

## 2. Decisions and direction by the team

- **Model selection.** Two candidate solutions were developed in parallel by different members. The team required that both be scored on identical data with identical formulas before any choice, and took each task from the solution that scored better: Task 1 and Task 2B from one, Task 2A from the other.
- **Independent re-checks.** The team required, at each stage, that the labels be re-derived from the raw files, that every reported figure be recomputed from row level predictions, and that the raw data be searched for structure the models had not used. The after-payday feature in Task 1 was adopted on that basis.
- **Content of the notebook.** On reading the notebook the team identified what it did not show and required it to be added: data quality checks (missing values, duplicates, validity), distributions and feature target association, outlier treatment with a test of capping, the full set of classification and regression metrics, a leakage audit, comparison with simpler models, and an error analysis.
- **Task 2B.** The team reviewed the alternative builds of the plan and adopted the one that, among the plans tied on every other goal, has the fewest late arrivals. It obtained the organisers' `check_allocation.py` and required that the submitted plan pass it.
- **Stated limitations.** The team required that the limitations found by the reviews be written into the package: dependence on same-day road conditions, the small advantage of the blend over the simpler pipeline, the weak Tech forecast, and the absence of an automated hyperparameter search.
- **Build.** The team decided that the models, submissions, validation outputs and the experiments and final notebooks are built end to end on one Windows machine, and that differences between operating systems are documented (`README.md`).
- **Standard of presentation.** The team set the standard for headings, comments, figures and wording, and rejected a draft that did not meet it.

## 3. Team contributions

| Team member | Contribution | AI-assisted |
|---|---|---|
| Tharusha Udana | First candidate solution: Task 1 pipeline, Task 2B solver and policy; repository set-up | Partly: direction and decisions by the member, implementation by the assistant |
| Dinusha Ekanayake | Second candidate solution (source of the Task 2A demand model); consolidation into this package; the review decisions in section 2; the Windows build | Partly: direction, review and decisions by the member, implementation by the assistant |
| Kavinda Mihiran | Final improvement pass: Task 2B selection among tied plans, recency weighting in Task 2A, first run of the organisers' checker; review of the package from the judges' point of view and the final submission folder | Partly: direction and decisions by the member, implementation by the assistant |

## 4. How the tools were used

| Item | Statement |
|---|---|
| Tool | **Claude Code**, Anthropic's coding assistant. It is a general-purpose assistant that writes and runs code on instruction. It is not an AutoML or low-code tool and is not part of any model or of the inference pipeline. |
| Other tool | **ChatGPT** was asked once for an independent review of the final notebook. Its comments (leakage audit, reproducibility, justification of the ensemble, Task 2A segment errors, wording on the inferred orders, explanation of the Task 2B policy) were checked against the package and addressed. It produced no code, model or prediction. |
| Instructions given (summary) | State the requirements of the Challenge Booklet and the kickoff session. Audit each candidate solution and compare them on identical data. Build one package from the stronger parts. Verify that no reported figure is unsupported. Look for structure in the data that the models miss. Add the analyses listed in section 2 to the notebook. Rewrite headings, comments and documents to a professional standard. Check the package against the Challenge Booklet and the judging criteria. Re-run the changes that were examined and not adopted. Rebuild on Windows and document cross-platform behaviour. |
| Control of modelling choices | A change was adopted only if it passed a test stated before the run: for Task 1, lower lateness log loss and lower service MAE in both time folds; for Task 2A, lower pooled WAPE and better at 18 or more of the 25 forecast origins. The eight changes rejected under these rules are re-run by `src/final_checks.py`, with the results in `models/validation_final_checks.csv`. |
| Control of reported figures | Figures in the documents are recomputed from saved row level predictions (`models/validation_*.csv`). The saved models are reloaded in the last cell of the final notebook and by `python -m src.inference --check`, and reproduce the submitted predictions exactly. The Task 2B plan passes the organisers' `check_allocation.py` and the team's own rule checker. |

## 5. Compliance with the rules and data handling

- **No pre-trained models.** Every model is trained from scratch on the supplied data by `train.py`.
- **No proprietary API in modelling or preprocessing.** The package makes no network call. The assistant was a development tool only.
- **No low-code, no-code or fully automated modelling tool.** Labels, features, model types, hyperparameters and blend weights are written explicitly in the code; no automated model search or hyperparameter search was used.
- **Data handling.** The pipeline sends no data anywhere, and the raw data files are not included in this package. During development the data files were in the working folders of the Claude Code sessions, one of which was cloud-hosted, so the file contents the assistant read (code, outputs and data samples) were processed by Anthropic's service. The data is also held in the team's private GitHub repository. The data has not been published or shared with any other party.

## 6. Development record

1. **First exploration.** Two AI agents worked independently under a coordinating agent. One built gradient boosted ensembles with a route simulator and a CP-SAT allocation model; the other derived how the data was generated and built the Monte Carlo route simulator, a Tweedie GLM demand model and an allocation model with its own rule checker. Each re-ran the other's code on identical folds. The Task 1 pipeline, the Task 2B solver and the Task 2B policy come from this stage.
2. **Alternative solution and model selection.** A separate AI-assisted session built a second solution in one notebook. Its Task 2A demand model (order schedule x expected volume per order, with the inference of never-run orders from `delivery_id` gaps) was selected after both demand models were refitted on identical hold-outs (25 forecast origins, 10 weeks each) and it was more accurate at every origin; the other is kept as the benchmark in `src/task2a_benchmark.py`. Task 1 was compared on identical validation rows and the first pipeline was kept. The first Task 2B plan was kept because it serves the same number of orders with more chilled volume.
3. **Independent audit.** AI review agents re-derived the labels from the raw files, re-ran training and validation, re-implemented the 7 Task 2B rules, and checked the documents against the files. Their findings, including an overstated reproducibility claim and a non-comparable Task 2A metric, were corrected.
4. **Merge.** The selected parts were merged into one package and the Task 2A model was moved from the notebook into `src/task2a_demand.py`.
5. **Data review.** A further review of the raw data led to three changes, each checked by a test stated in advance: the Task 1 feature for the two days after a payday; the Task 2B rule that an ambient vehicle runs one Fresh trip, with a timeline that counts the drive back to the depot; and corrections to the preprocessing document.
6. **Evaluation and documentation.** At the team's direction (section 2) the notebooks were extended with the data quality checks, exploratory analysis, leakage audit, full metrics, comparison models, outlier analysis and uncertainty estimates; the documents were restructured and the architecture diagrams redrawn. No model or prediction changed at this stage.
7. **Final improvement pass (2026-10-07).** Every source file was reviewed, the organisers' checker was run, and further changes were tested. Two were adopted: the final Task 2B stage that picks, among the 20 equally good reefer plans, the one with the fewest late arrivals (4 to 3), and recency weighting of the Fresh chilled volume regression in Task 2A (chilled WAPE 2.17% to 2.12%).
8. **Windows build (2026-10-08).** The package was rebuilt end to end on one Windows machine: models, submissions, validation outputs and notebook outputs. The eight changes that had not been adopted were re-run by `src/final_checks.py` with the same outcome. The submitted files are those of this build (`models/retrain_comparison_log.txt`).
9. **Review from the judges' point of view (2026-10-08, after the build).** The package was reviewed against the Challenge Booklet's deliverables and judging criteria. The changes that followed alter no model and no prediction: `python -m src.inference --check`, which rebuilds the submitted files from the saved models; standard pickle `.pkl` copies of the model files (`src/export_pickle.py`); scoring of outlets and vehicles that do not occur in the training routes, which previously stopped with an error, and a clear error for an unknown district; sections 7 to 12 of the EDA notebook, including the Tech error that remains when the number of orders is known; and the comparison of models, the operating rules and corrections in the documents. The EDA notebook and the `.pkl` copies were produced on a Linux laptop, and the check confirms that the submitted files are unchanged.
10. **Robustness checks and consolidation (2026-10-08).** The validation claims were tested by `src/robustness_checks.py` (a validation window used for no model decision, simulation settings, coverage of the uncertainty outputs and others; experiments notebook, section 9), formal hypothesis tests were added (section 8), and conclusions were reworded to what these results support. The team compared the package with an independent review and with a notebook from the previous year's competition, and directed the additions to the final notebook (first rows and summary statistics, model source shown inline, metric definitions). The two working copies of the package were then merged into this one, and the three notebooks were executed again and the `.pkl` copies written again on the Windows build machine. No model and no prediction changed.

## 7. Changes of 9 October 2026 for this package

| Part | What changed | AI assistance |
|---|---|---|
| Task 1 | The three-library blend of the earlier package was replaced by a simpler model, a Hybrid Monte Carlo and LightGBM ensemble (`mc_task1.py`, `parallel_model.py`, part 1 of the final notebook). A team member built it and chose it over the earlier blend after comparing both on a six-week holdout | Code and text written with the AI coding assistant under the member's direction, on the terms of section 4; the choice of the simpler model was the member's |
| Task 2A | A model selection study was added (`notebooks/Xception_Task2A_ModelSelection.ipynb`): eleven approaches on the same weeks, tests, residual analysis. The bottom-up order regression was kept; its three constants are now computed from the data and the recency half-life was chosen on the study's selection weeks. The model was fitted again on the full history and a new forecast file written (part 2 of the final notebook) | Code, runs and text by the AI coding assistant under a member's direction. The member required a fair comparison, had the notebook reviewed twice by independent AI review agents, and had overstated statements removed |
| Task 2B | No change to the allocation, the policy or the solver. Part 3 of the final notebook checks the allocation file again | The checking cells were written by the AI coding assistant |
| Final notebook | Part 1 is the notebook executed by the member who built the Task 1 model. Parts 2 to 4 and the overview were written and executed with the AI coding assistant. The team decided the structure: only the finalised approach in the final notebook, all experiments in supporting notebooks | As stated |

The rules of section 5 hold for these changes as well: no pre-trained model, no proprietary API in the pipeline, no low-code or automated modelling tool.
