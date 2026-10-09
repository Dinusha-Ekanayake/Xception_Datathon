# Is the 2-Pipeline Blend Really Better? Hypothesis Tests

**Question.** The 2-pipeline blend scored slightly better than our Monte Carlo + ML model. Is that advantage real, and is it large enough to matter?

**Data.** We tested both models on the same 5,173 unseen deliveries (3 Jan – 14 Feb 2026, spread over 37 days; 678 of the deliveries were late). Every test is *paired*: each delivery is compared with itself under both models.

## How we tested

**Resampling by day (main test).**
- Deliveries on the same day share traffic, road conditions and calendar effects, so they are not independent.
- The main test therefore resamples whole days (a cluster bootstrap, 10,000 resamples).
- Treating every delivery as independent would make p-values look smaller than they really are.
- For reference, we also report the classic per-delivery tests: a paired t-test and a Wilcoxon test for service error, and an exact McNemar test for yes/no outcomes.

**Two questions for each measure.**
1. **Difference test.** Is the blend's advantage different from zero? Null hypothesis: the two models are equally accurate.
2. **Equivalence test (TOST).** Is the advantage smaller than a practical margin? The margins were set as follows:
   - **Service time, ±1 minute.** Every service time in the data is recorded in whole minutes. A gap below 1 minute is smaller than the data's own resolution, and no dispatcher would change a plan because of it.
   - **Lateness measures, ±1 percentage point.** For late/on-time correctness, 1 point is about 52 of the 5,173 deliveries. For late deliveries caught, 1 point is about 7 of the 678 late deliveries.

A positive "blend advantage" means the blend did better.

## Results

| Measure | Blend advantage | 95% CI (by day) | p-value (by day) | Significant difference? | Classic test p-value | Practically equivalent? |
|---|---|---|---|---|---|---|
| Average service error | 0.14 min | [0.07, 0.21] | < 0.001 | **Yes**, but tiny | t-test < 0.001; Wilcoxon < 0.001 | **Yes**: entirely inside ±1 min |
| Service within ±5 min | 0.7 pts | [0.1, 1.3] | 0.031 | Borderline | McNemar 0.074 (not significant) | Not shown: the upper limit reaches 1.2 pts |
| Late/on-time correct | 0.2 pts | [−0.1, 0.5] | 0.235 | **No** | McNemar 0.253 | **Yes**: inside ±1 pt |
| Late deliveries caught | 1.2 pts | [−0.4, 2.7] | 0.179 | **No** | McNemar 0.229 | Not shown: only 678 late deliveries, so the interval is wide |

Most deliveries get the same answer from both models. The McNemar test looks only at the deliveries where the two models disagree:

| Disagreements | Blend right, ours wrong | Ours right, blend wrong |
|---|---|---|
| Late/on-time call (all 5,173 deliveries) | 36 | 26 |
| Late deliveries caught (of 678) | 21 | 13 |

## What this means

1. **Lateness: no significant difference.**
   - On late/on-time correctness, the blend's advantage is not significant (p = 0.24). The equivalence test confirms the two models are within 1 percentage point of each other.
   - On late deliveries caught, the blend's advantage is not significant either (p = 0.18).
   - Out of 5,173 deliveries, the two models disagree on only 62 late/on-time calls. The blend wins 36 of those and ours wins 26, a split that chance easily explains.
2. **Service time: a real difference, but too small to matter.**
   - The blend's 0.14-minute advantage *is* statistically significant. With 5,000+ paired deliveries, even an 8-second difference can be detected.
   - The whole confidence interval (0.07–0.21 min, roughly 4–13 seconds) sits far inside the ±1-minute margin, so the two models are **practically equivalent**.
   - The data itself is recorded only to the nearest minute.
3. **Within ±5 min: borderline.**
   - Significant when resampling by day (p = 0.03), but not under the classic McNemar test (p = 0.07).
   - In either case the effect is under 1 percentage point, about 37 deliveries out of 5,173.

## Conclusion

- **Lateness:** the blend has no statistically significant advantage over our model.
- **Service time:** the blend's advantage is statistically detectable but practically negligible, about 8 seconds per delivery. That is well inside the 1-minute resolution of the data.

Against that small gain, the blend costs:
- about twice as many trained models (11 or more vs 6);
- three libraries instead of one;
- an 11× larger file;
- 2–3× slower predictions;
- 7–10× slower training.

It also cannot be used for step-by-step "what-if" route planning. These tests support choosing the Monte Carlo + ML model.

## Reproduce
Run `python task1_mc/significance_test.py`. It refits our development model with the same seeds and loads the blend's saved validation predictions. Per-row predictions are saved in `significance_rows.csv`, and the full results in `significance_results.csv` / `.json`.
