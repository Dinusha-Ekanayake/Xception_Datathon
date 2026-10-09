# Parallel vs Sequential: Two Ways to Combine the Simulator and LightGBM

## The two designs

**Sequential (our submitted model, `task1_mc_model.joblib`)**

```
Monte Carlo simulator ──► 12 simulator features ──► LightGBM corrector ──► answer
                         (+ 48 static features)
```

The simulator's output is an *input* to the LightGBM. The LightGBM learns how far to trust the simulator and when to adjust it.

**Parallel (new, `task1_parallel_model.joblib`)**

```
             ┌─► A: Monte Carlo simulator ──► P(late), service ─┐
features ────┤                                                   ├─► weighted average ──► answer
             └─► B: LightGBM (48 static features) ──► P(late), service ─┘
```

The two branches never see each other's output; each makes its own prediction. The final answer is a weighted average:
- **P(late):** averaged in log-odds space, 30% simulator and 70% LightGBM.
- **Service time:** 55% simulator and 45% LightGBM.

**How the weights were chosen:** from out-of-fold predictions on the development period (2024-01-01 → 2026-01-02), so the holdout played no part in the choice. The weight search is saved in `weight_search_dev.csv`.

Both designs use the same simulator and 6 LightGBM models in total.

## Results on the holdout

Both models were scored on the same 5,173 unseen deliveries (3 Jan – 14 Feb 2026), of which 678 were late.

| Model | Avg service error | Service RMSE | Within ±5 min | Late/on-time correct | Late caught | False alarms | Late log-loss | Late AUC |
|---|---|---|---|---|---|---|---|---|
| Branch A alone (simulator) | 3.78 min | 6.19 | 77.1% | 94.4% | 479 | 91 | 0.1391 | 0.970 |
| Branch B alone (LightGBM) | 3.79 min | 6.18 | 76.6% | 94.4% | 493 | 104 | 0.1347 | 0.974 |
| **Parallel** | **3.76 min** | **6.15** | 76.9% | **94.6%** | 487 | **87** | 0.1324 | 0.975 |
| **Sequential (ours)** | 3.80 min | 6.38 | **77.0%** | 94.4% | 481 | 91 | **0.1278** | **0.977** |

## Is the difference real? Paired tests, resampled by day

A positive value means the sequential model is better.

| Measure | Sequential advantage | 95% CI | p-value | Significant? |
|---|---|---|---|---|
| Average service error | −0.041 min | [−0.078, −0.013] | 0.003 | **Yes, parallel is better** |
| Service within ±5 min | +0.08 pts | [−0.45, 0.61] | 0.82 | No |
| Late/on-time correct | −0.19 pts | [−0.55, 0.19] | 0.33 | No |
| Late log-loss | +0.0046 | [0.0011, 0.0084] | 0.013 | **Yes, sequential is better** |

## The development period tells the same story

| | Late log-loss | Service error |
|---|---|---|
| Parallel (out-of-fold, best weights) | 0.1483 | 4.058 min |
| Sequential corrector (5-fold time-blocked CV) | **0.1455** | 4.171 min |

The two development numbers were produced slightly differently, so treat this as supporting evidence rather than an exact match.

## Practical cost

| | Parallel | Sequential |
|---|---|---|
| Trained LightGBM models | 6 | 6 |
| Model file size | 7.4 MB | 2.9 MB |
| Final training time | about 1 min | about 4 min |
| Load and predict 5,014 test orders | 2.9 s | 2.8 s |

- **Parallel trains faster** because it needs no out-of-fold simulator runs at training time. The weight search ran only once, on the development period.
- **Its file is larger** because branch B's LightGBM works without the simulator's summary and needs bigger trees.

## What this means

1. **Lateness: sequential wins.**
   - The chance of being late depends on how the whole route unfolds: delays carry forward, late arrivals unload slowly, and so on.
   - When the LightGBM can *read* the simulator's late-by distribution, it learns when that distribution is too optimistic or too pessimistic. A fixed weighted average cannot do that.
   - Result: sequential log-loss is 0.1278 against 0.1324 (p = 0.013), and its probabilities are the best calibrated.
2. **Service time: parallel wins, by a small margin.**
   - The simulator's average handling time is already a strong answer. The sequential corrector adds a little noise on top of it.
   - A plain average of two independent estimates has lower variance.
   - The gap is 0.04 min (about 2.5 seconds per delivery). It is statistically significant (p = 0.003) but practically tiny.
3. **The late/on-time calls are the same.** The 0.19-point difference is not significant (p = 0.33).

### Possible hybrid

The evidence points to **P(late) from the sequential model and service time from the parallel model**. On the holdout, that combination gives:
- late log-loss 0.1278;
- average service error 3.76 min.

Both choices are supported by the development-period numbers, not only the holdout. The submitted model is still the sequential one.

## Files

| File | Content |
|---|---|
| `parallel_task1.py`, `run_parallel.py` | Model code and the experiment |
| `task1_parallel_model.joblib` | Parallel model trained on all training data |
| `submission_task1_parallel.csv` | Its test predictions: mean service 18.24 min, mean P(late) 0.215 |
| `holdout_comparison.csv`, `significance_parallel_vs_sequential.csv`, `weight_search_dev.csv`, `practical_comparison.csv`, `parallel_log.txt` | Results |
