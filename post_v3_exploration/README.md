# Exploration after v3.1 (not part of the submission)

These experiments were run apart from `datathon_final_v3` to see whether any further change was worth making. None was adopted. Run `python post_v3_exploration/explore.py` from the repository root; results are in `results.csv`. Three windows are scored: the two validation folds and the extra window 2025-08-18 to 2025-09-27.

| Experiment | Result | Decision |
|---|---|---|
| Service time: L1 model alone, L2 model alone, or their average | Inside the final blend the average has the lowest MAE in all three windows (3.555, 3.717, 3.275 minutes). L1 alone is worse on MAE in two windows and on RMSE in all three. L2 alone has a lower RMSE in two windows and a higher MAE in all three. | Keep the average |
| Lateness as a correction to the simulator, sigmoid(logit(p_sim) + trees) | Log loss 0.1511, 0.1287, 0.1173 (100 rounds) against 0.1512, 0.1283, 0.1168 for the final blend | No gain; not adopted |
| Clipping bounds of the final probabilities | Log loss is identical for bounds from 0.0001 to 0.001 and rises from 0.002 upward | Keep 0.0005 |
| Ambiguous stops (expected margin 0 to 60 minutes, 22% to 24% of legs) | The final blend has the lowest log loss in all three windows (0.378, 0.349, 0.340); the differences between models are at most 0.005 | Supports the blend; small |
| Log loss expected if the probabilities were exactly right | Expected 0.148, 0.135, 0.127 against observed 0.151, 0.128, 0.117 | The observed loss is at the level the model's own uncertainty implies |

Not attempted: a service-time model that mixes separate on-time and late distributions, and a weekly forecasting baseline that is given each outlet's ordering weekdays.

The extra window was used here to compare designs, so it no longer counts as untouched for any change that might be taken from these experiments.
