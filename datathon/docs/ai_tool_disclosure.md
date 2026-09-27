# AI tool disclosure

## How AI tools were used

This solution was developed with **Claude Code**, Anthropic's agentic coding assistant, running as several AI agents under human direction:

- **Agent A: accuracy-first.** Gradient-boosted ensembles (LightGBM/XGBoost/CatBoost), a route simulator, and a CP-SAT allocation model.
- **Agent B: mechanism-first.** Reverse-engineered the data generator (label evidence, travel and service mechanisms), built the Monte-Carlo route simulator, the Tweedie GLM demand model and the MILP/CP-SAT allocation with an independent checker.
- **Coordinator agent.** Ran the process: independent proposals, then a cross-critique in which each agent re-ran the other's code on identical folds, then convergence on the decisions recorded in the design notes.

The agents wrote the Python code (data preparation, label construction, feature engineering, models, validation, optimisation), ran the experiments, and drafted this documentation. Every modelling choice in the final package is backed by measured validation results produced by that code.

**Compliance**
- **No pre-trained models.** Every model is trained from scratch on the supplied data.
- **No AutoML or low-code tools.** Models, features and hyperparameters were written explicitly in code.
- **No proprietary APIs are used for modelling or preprocessing.** The AI assistant was used as a development tool. It is not part of the model or the inference pipeline.
- **Data confidentiality.** The pipeline itself sends no data anywhere. However, development ran in a cloud-hosted Claude Code session: the data files were placed in that session's private container, and the file contents the agents read (code, outputs and data samples) were processed by the assistant's service. The data files, predictions and model files were never committed to the source repository. The team should confirm this is acceptable under the competition's data terms before submitting.

## Team contributions (TO BE COMPLETED BY THE TEAM)

> **Fill in honestly before submission.** Describe what each team member did personally. For example: problem framing, reviewing and verifying the agents' label logic, checking results, choosing between alternatives, writing or editing documentation, recording the demo video. Also describe which parts, if any, were done without AI assistance.

| Team member | Contribution | AI-assisted? (yes / partly / no) |
|---|---|---|
| _name_ | _..._ | _..._ |
| _name_ | _..._ | _..._ |

**What the team verified independently:** _..._

**Prompts and instructions given to the AI agents (summary):** _..._
