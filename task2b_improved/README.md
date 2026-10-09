# Task 2B: a reefer plan with no late arrival

This folder holds an improved Task 2B allocation, kept apart from the submitted package. Nothing in `datathon_final_v4/` is changed by it. The Task 1 and Task 2A files are not involved.

## Result

| | Submitted plan (`datathon_final_v4`) | Plan of this folder |
|---|---|---|
| Orders served | 77 of 85 | 77 of 85 |
| Chilled orders served | 19 of 26 | 19 of 26 |
| Orders required by rules 1 and 2 of the policy | all served | all served |
| Chilled volume served | 130.96 m³ | 124.34 m³ |
| Stops arriving after window close, on the timeline with the return drive | 3 as numbered, 2 with the better trip order | 0 |
| The same with 15 minutes of reloading at the depot | 4 as numbered, 3 with the better trip order | 1, by 4 minutes |
| Seven feasibility rules, organisers' `check_allocation.py` | passed | passed |
| Trips and vehicles | 27 on 17 | 27 on 17 |

The submitted plan maximises the chilled volume first and looks at the delivery windows only among the plans that tie. With 26 chilled orders and 4 reefers, every feasible trip and pair of trips can be listed, so this plan makes "no arrival after window close" a goal directly after "most orders served". It costs 6.62 m³ of chilled volume: S1-021 (Colombo, 9.90 m³) is served and S1-058 (Galle, 16.52 m³) is deferred. The 59 ambient rows of the allocation are identical to the submitted file.

## Files

| File | Contents |
|---|---|
| `Xception_Task2B_Improved.ipynb` | The analysis, executed: the submitted plan on a clock, the exact search, the plan, checks, alternatives, sensitivity |
| `task2b_reefers.py` | The exact search and the timeline used by the notebook |
| `submission_task2b.csv` | The allocation, in the format of the submission template (written by the notebook) |
| `task2b_policy_improved.md`, `.pdf` | The one-page policy rewritten for this plan (same structure as `docs/task2b_policy.md`) |

## Running it

```
cd task2b_improved
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 Xception_Task2B_Improved.ipynb
```

The notebook reads the code and data of `../datathon_final_v4` and the organisers' `../check_allocation.py`, and writes `submission_task2b.csv` in this folder. It runs in about 19 minutes on the build laptop; the plan itself is found in about 80 seconds, and most of the rest is the table of alternatives.

## Adopting the plan

Replacing the allocation alone would leave the package inconsistent, because several documents describe the submitted plan. To adopt it:

1. Replace `submissions/submission_task2b.csv` with the file of this folder.
2. Replace `docs/task2b_policy.md` with `task2b_policy_improved.md` and regenerate its PDF (it fits one page).
3. Copy `task2b_reefers.py` into `src/` and bring sections 3 to 5 of the notebook into section 10 of the final notebook.
4. Update the appendix, the trip sheet, the README, the architecture page, the final notebook text and the demo slides where they quote the figures below.

| Figure | Submitted plan | This plan |
|---|---|---|
| Chilled volume served | 130.96 of 181.63 m³ | 124.34 of 181.63 m³ |
| Volume served in total | 318.53 of 409.86 m³ | 311.92 of 409.86 m³ |
| Late stops on the stricter timeline | 3 (16, 24 and 87 minutes) | 0 |
| Chilled orders deferred | S1-021, S1-056, S1-064, S1-067, S1-071, S1-073, S1-075 | S1-056, S1-058, S1-064, S1-067, S1-071, S1-073, S1-075 |
| Chilled volume returning the next day | 50.67 m³ | 57.29 m³ |
| Cost of our choices against the seven rules alone | 2 orders, 9.76 m³ | 2 orders, 16.38 m³ |
| Ambient trips and vehicles | best found | proven minimal by counting (notebook, section 8) |

## Limits

- The timeline is the team's own check; the seven feasibility rules contain no window rule. It uses free-flow travel and, in the base case, no reloading time.
- The plan is on time in the base case and has one stop 3 or 4 minutes late if reloading takes 15 minutes or the vehicles leave 14 minutes late. With both, or with 30 minutes of reloading, more stops are late (notebook, section 7).
- 19 chilled orders remains the maximum once rule 1 is applied; the plan does not serve more orders than the submitted one.
