# Demand deep dive: findings

Team Xception, Tech-Triathlon 2026 Datathon. Work done after the submission (28 and 29 October 2026) as a study of what drives Waypoint's order volume and as validation of our Task 2A model. Branch `demand-deep-dive`.

**Data.** The original competition files, read and never changed: 97,321 orders from 1 January 2024 to 28 March 2026 (92,307 in `deliveries_train.csv`, 5,014 in the Task 1 test inputs), 120 outlets, 695 operating days. Official Sri Lankan public holidays from the `holidays` Python package (`sri_lanka_public_holidays_2024_2026.csv`). Daily rainfall for the 12 districts from the Open-Meteo historical archive (`validation/weather/`).

**Where everything is.**

| File | Contents |
|---|---|
| `Demand_Deep_Dive.ipynb` / `.html` | The full study: 12 sections, 17 charts, a written finding under every output |
| `charts/` | Every chart as a PNG. Start with `00a1` to `00a3` (seasonality) and `00b_*` (weekly demand with every spike labelled) |
| `spike_atlas_every_spike.csv` | Every weekly spike of the six depot and brand series, split into its causes |
| `validation/` | The tests behind sections 3 to 9 of this document, with their saved results in `validation/results/` |
| `deep_dive_lib.py` | Loading, calendar features, models, weekly decomposition, chart style |

---

## 1. Summary

Demand in this data is predictable, four patterns were hidden in it, and the Sri Lankan holidays that `calendar.csv` does not list do not move it.

| # | Finding | Status |
|---|---|---|
| 1 | The number of orders is fixed by schedules; only the size of each order varies | Verified |
| 2 | Orders that fall on a closed day are lost, not moved | Verified |
| 3 | Two paydays a month (the 25th and month end), each lifting orders for exactly three days | Verified |
| 4 | Festivals differ fourfold in size; the build-up is a straight line over 10 days | Verified |
| 5 | Hidden: two Style peak weeks, ISO weeks 10 and 32, every year | Verified as real; cause not proven |
| 6 | Hidden: the nearest-payday feature of our Task 2A model mislabels 27 February 2025 and 2026 | Verified; no effect on the forecast |
| 7 | Hidden: short regional demand swings, about 2%, 3 to 5 days, separate per depot | Verified as real; cause unknown |
| 8 | 42 official holidays missing from the calendar have no effect (79 tests) | Verified |
| 9 | 280 of 281 weekly spikes are explained by named causes | Verified |
| 10 | 8.8% of Peliyagoda's chilled orders are not delivered on their day, driven by the number of chilled stops | Verified |
| 11 | Our submitted Task 2A forecast agrees with an independent model within 0.1% | Verified |

---

## 2. How demand works

### The number of orders is fixed by schedules

- Every one of the 80 Fresh outlets orders ambient goods on every operating day: exactly 80 orders on every one of the 695 days.
- Every Fresh outlet orders chilled goods on exactly 4 fixed weekdays; every one of the 25 Style outlets on exactly 1 fixed weekday.
- Tech orders arrive at random, like a Poisson process: 2.59 orders a day on average, variance 2.39, goodness of fit p = 0.10. Festivals (x0.99, p = 0.94) and paydays (x1.06, p = 0.31) do not change how many Tech orders are placed, only how large they are. One Tech outlet orders about once a week (median gap 6 days, 90% within 14).
- So 80 to 89% of the week-to-week variation of Fresh and Style volume comes from the size of orders; for Tech, 62 to 69% comes from the random number of orders.
- An order's volume is its number of units times an almost fixed size per unit (0.037 m3 for Fresh, 0.238 for Style, 0.705 for Tech; correlation of units and volume 0.95 to 0.97).

### Closed days: demand is lost, not moved

- Seven weekdays were closed in the history: 13 April 2024, 1 May 2024, 25 December 2024, 14 and 15 April 2025, 1 May 2025, 25 December 2025.
- All 35 Style outlets whose ordering day was closed placed no order that week. Chilled outlets placed 3 (317 cases) or 2 (68 cases) chilled orders instead of 4.
- No catch-up the next day: Fresh ambient -1.2% (p = 0.27), chilled +0.8% (p = 0.43).

### What changes the size of an order (final model, R2: Fresh 0.92 to 0.93, Style 0.75, Tech 0.80)

| Driver | Fresh | Style | Tech |
|---|---|---|---|
| Trend | +6.1% a year | +1.8% a year | +9.7% a year |
| Monsoon months | -2.1% | -4.0% | -2.5% |
| Weekday (vs Monday) | Tue -8%, Wed -6%, Thu +3%, Fri +16%, Sat +10% | one fixed weekday per outlet | noisy |
| Payday and the 2 days after | +14% | about +9% | about +20% |
| Yearly cycle without festivals and paydays | within about 3% | | |

### Paydays

- `calendar.csv` has 59 paydays, two a month. One rule reproduces all of them: the 25th and the last day of each month, moved to the Saturday when it falls on a Sunday (6 were moved). Paydays on a closed day were not moved (25 December 2024 and 2025).
- The 25th is the public-sector pay day in Sri Lanka (a 2021 notice that May salaries "will be paid on the 21st and not on the 25th"). That month end is the private-sector pay day is an assumption we could not verify.
- Both paydays have the same effect: Fresh +14.5% after the 25th, +14.3% after month end (p = 0.72).
- The lift lasts exactly three days, counted in calendar days since the last payday (AIC -52,129 against -51,995 for the nearest payday and -51,377 for operating days).

### Festivals of `calendar.csv` (lift at the top of the 10-day build-up)

| Festival | Fresh | Style |
|---|---|---|
| New Year (April) | +92% | +150% |
| Christmas | +69% | +126% |
| Deepavali | +47% | +82% |
| Vesak | +36% | about +16% |
| Esala (Kandy Perahera) | +25% | +13% (once the Style weeks are in the model) |
| Thai Pongal | +24% | about +11% |
| Poson | +20% | not significant |

- The build-up starts about ten days before the festival, where the calendar's ramp starts, and rises in a straight line (residuals of a linear ramp within 1.6% for Fresh at every step).
- Demand is back to normal the day after; in the seven days after a festival Fresh stays within 1.4% of the model.
- One ramp per festival is necessary: a single festival feature would be wrong by a factor of four between New Year and Poson.

---

## 3. The hidden patterns

### 3.1 Two Style peak weeks

| | ISO week 10 | ISO week 32 |
|---|---|---|
| Effect in the model | +51% (t = 14.6) | +57% (t = 12.6) |
| 2024 | +38.5%, 100% of Style outlets above their usual | +54.1%, 100% |
| 2025 | +34.1%, 92% | +21.4%, 76% |
| 2026 | +37.4%, 96% | not yet in the data |

What we know:
- **More units, not bigger items.** Units +54% in both weeks (t = 13.2 and 10.3); volume per unit unchanged (-2.2% and +3.2%, not significant). Units per outlet go from about 38 to 53 to 58.
- **National.** Kandy +36.9%, Peliyagoda +43.1% (difference p = 0.25); the same at every dock type and in every district.
- **Exactly Monday to Saturday of the ISO week, and new demand.** The week before (+0.1%, p = 0.96) and the week after (-3.4%, p = 0.10) are normal, so nothing is borrowed from neighbouring weeks.
- **Not chance.** Shuffling week labels within each year (20,000 times): a week as high as week 10 in both years p = 0.038; both weeks together p = 0.0005. Week 10 of 2026, which was not used to find the pattern, is higher than all 150 other Style weeks.
- **It distorts the Esala estimate when left out.** Without the Style weeks the model gives Esala +46% for Style; with them, +13%.

Causes we tested:

| Candidate | Result |
|---|---|
| International Women's Day (8 March) for week 10 | **Plausible, not provable.** 8 March falls in ISO week 10 in all three years (Friday 2024, Saturday 2025, Sunday 2026). Only one Style order in three years falls on a day that would separate "the week of 8 March" from "ISO week 10". Sri Lankan fashion retail has run Women's Day offers (Softlogic, 15% for women across Mango, Levi's, Nike, Giordano, March 2013) |
| Esala / Kandy Perahera for week 32 | **Ruled out.** The final perahera was 19 August 2024 and 8 August 2025 (11 days apart) while the peak stayed in week 32. In 2024 week 32 had almost no Esala build-up and rose +54%; in 2025 it overlapped the full build-up and rose only +21%. A Kandy event would not lift Colombo equally |
| School vacation for week 32 | **Ruled out.** The second term ended 16 August 2024 and 7 August 2025 (9 days apart) while the peak stayed in week 32 |
| Public holidays | **Ruled out.** The holidays inside the peak weeks change every year: Maha Shivaratri in week 10 of 2024, Medin Poya in week 10 of 2026, Nikini Poya and the Esala day in week 32 of 2025, none in week 32 of 2024 or week 10 of 2025 |
| Weather | **Ruled out** (section 3.3) |

Most likely: a company event fixed to those calendar weeks, such as a brand sale week. A promotions calendar from the business would settle it.

### 3.2 The payday flaw in our Task 2A feature

- Our Task 2A model assigns each day to the **nearest** payday. In most months the two paydays are 5 or 6 days apart and this works. In February 2025 and 2026 they were 3 days apart (25th and 28th), so the 27th, really day 2 after the 25th, was assigned to the 28th and lost its payday lift.
- Over the whole calendar (to 28 June 2026) the two rules disagree on exactly two dates: Thursday 27 February 2025 and Friday 27 February 2026. These were the two most unusual Fresh days of the history under the nearest rule (z = +7.9 and +8.3) and ordinary under the correct rule.
- February 2024 was not affected: its paydays were Saturday 24th (the 25th was a Sunday) and Thursday 29th, 5 days apart.
- No disagreement falls in the forecast weeks (30 March to 7 June 2026), so the submitted forecast is unaffected.
- Task 1 counts days since the last payday, which is correct.
- **Fix:** count days since the last payday.

### 3.3 Short regional swings

- **Real.** The daily residual of each depot is correlated with the day before: 0.37 in Kandy and 0.42 in Peliyagoda, against 0 +/- 0.07 for pure noise; shuffling residuals across days never gave more than 0.11 in 300 tries. The daily spread is 2.81% against 2.10% expected from order noise in Kandy, 2.58% against 1.67% in Peliyagoda.
- **Shape.** All outlets of a depot move together by about 2% (pairwise outlet correlation 0.016 to 0.018); ambient and chilled orders of a day move together (correlation 0.28 in Kandy, 0.42 in Peliyagoda); each day keeps about a third of the previous day's level (autoregressive terms 0.30 and 0.17 in Kandy, 0.33 and 0.21 in Peliyagoda), so a swing fades in 3 to 5 days. The two depots move independently (correlation -0.04 to -0.05 at every time scale).
- **Causes ruled out:**
  - weather: rainfall in all 12 districts against each district's demand, correlations -0.07 to +0.10; only Matale had p = 0.011, which becomes p = 0.13 after correcting for 12 tests;
  - delivery: travel delays, departure delays and unloading time, correlations -0.05 to +0.10;
  - road disruption: t = 0.60, p = 0.55;
  - holidays, day of month and any regular cycle;
  - single outlets: day-to-day correlation within an outlet 0.006.
- **Cause unknown.** In a real business this would be local events, competitors' promotions or word of mouth.
- **Consequence.** The swings leave about 2.1% of weekly Fresh volume unexplained in each depot. That is the floor of any weekly Fresh forecast, and our Task 2A error of about 2% on Fresh is at that floor.

### 3.4 What these patterns suggest about the data

The August peak stays on a fixed calendar week while every real event that could explain it moves; the swings ignore real weather in all 12 districts; the payday rule is exact for all 59 paydays. This suggests the competition data was generated from a calendar and a set of rules. Women's Day is the one real event that fits a Style peak. This is an inference, not a proven fact.

---

## 4. Sri Lankan holidays and festivals

- From 1 January 2024 to 28 March 2026 Sri Lanka had 59 official public holidays; `calendar.csv` contains 17 of them.
- The 42 missing: 23 Poya days, 3 Eid al-Fitr (Ramazan), 2 Eid al-Adha (Hajj), 2 Milad-un-Nabi, 3 Independence Day, 3 Maha Shivaratri, 2 Good Friday and 4 others (the day after Vesak, the day before New Year, special holidays). The depots were open on almost all of them.
- **79 tests, none significant after Holm correction** (smallest p = 0.013). They covered the day and the three days before every missing holiday, the whole Ramazan fasting month and its last 10 days, Lunar New Year, Valentine's Day, International Women's Day (outside the Style week), Black Friday and the first three days of each month.
- The same tests find the calendar festivals at once: on the build-up days Fresh orders are +27.5% (95% interval +21.5% to +33.4%), unloading takes 12.9 minutes longer and the late rate is 11.0 points higher. On the missing holidays: Fresh order size -0.2% (-2.4% to +2.0%), service time -0.1 minutes (-1.0 to +0.8), late rate +0.2 points (-3.3 to +3.6). So they matter for neither Task 2A nor Task 1.
- Calendar details:
  - the calendar's "esala" falls on the Nikini Poya day in August, the day of the final Kandy Esala Perahera (19 August 2024, 8 August 2025);
  - in 2026 the calendar's "poson" (30 May) is Adhi Poson, the extra Poya month of 2026; the regular Poson Poya is 29 June 2026;
  - in 2026 Vesak (1 May) falls on May Day and the depots are closed.

---

## 5. Every weekly spike, explained

**Method.** Each week of each depot and brand series is split exactly into: a normal week (trend and yearly cycle, every scheduled order placed, no event), closed days, the Tech order count by chance, festival, payday and Style week (split by exact Shapley values), and an unexplained part. A spike is a week more than twice its series' noise away from a normal week; an unexplained part is significant beyond three robust standard deviations of its series.

| Series | Unexplained part (robust SD) | Week-to-week variation explained |
|---|---|---|
| Fresh, Kandy / Peliyagoda | 2.34% / 2.43% | 93.5% / 93.4% |
| Style, Kandy / Peliyagoda | 7.41% / 5.81% | 84.0% / 91.2% |
| Tech, Kandy / Peliyagoda | 14.75% / 10.81% | 86.4% / 86.7% |

- **281 spikes; 280 explained.** Main causes: festival build-up 76, payday window 58 (mostly Fresh), Tech order count by chance 92, closed days 12, Style peak week 10, unexplained part largest but within noise 33.
- **One week stays unusual:** Peliyagoda Tech, week of 7 October 2024, +49% (unexplained +40%, z = 3.7); about two are expected by chance; no holiday that week.
- **Largest spikes:**
  - Kandy Tech, Christmas week 2025: +112% (festival +91%, order count +35%);
  - Peliyagoda Style, New Year week 2024: +107% (festival +106%);
  - Kandy Style, week 32 of 2025: +88% (Style week +60%).
- **Fresh peaks:** New Year 2025 +47%, Deepavali 2024 +32%. The deepest dip, April 2025, -32%, is the two closed New Year days.
- **Daily level:** after the final model, 22 days are beyond |z| = 3 against about 7 expected; they are the regional swings (for example 27 January to 1 February 2025, 2 to 6 September 2025, 2 and 3 October 2024), not recurring events.

---

## 6. Hidden demand: orders not delivered on their day

- 1,602 deferred and 393 never-run orders, 8.8% of Peliyagoda's chilled orders. Everything else is below 1.3%; Peliyagoda's ambient, Style and Tech orders are all served on the day.
- Deferred orders go out 1 day later (1,084), 2 days (480), 3 days (59), 4 days (8) or 5 days (2) later.
- The test file is missing 24 order numbers: never-run orders of the test period, which our Task 2A history counts as demand.
- **Where:** only the districts nearest the depot. Colombo 26% (normal-access outlets 33.1%, van-only outlets 0.2%), Gampaha 6.6%, Kalutara 0.2%, the other districts none. Most affected outlets: OUT010 49.5%, OUT012 45.8%, OUT008 44.9%, OUT009 42.3%, OUT006 42.0%, OUT011 42.0%.
- **When:** the busiest chilled weekdays. Tuesday 7.6 unserved a day (39 chilled orders), Monday 3.0 (30), Saturday 2.5 (35), Thursday 2.0 (38), Friday 1.6 (26), Wednesday 0.5 (28). Unserved orders rise with the day's chilled volume and level off at about 3.5 a day above about 57 m3.
- **Driver:** the number of chilled stops, not their volume. In Colombo and Gampaha each extra chilled order that day raises the odds of an order not being served by 13% (p < 0.001); the volume adds nothing once the count is known. Festival build-up days have no more unserved orders than other days (2.83 against 2.88 a day).
- **Action:** move some Tuesday chilled outlets to Wednesday or Friday, and add refrigerated capacity on the busiest days (in line with the Task 2B policy recommendation to release reefers VEH004 and VEH005).

---

## 7. What it means for our models

| Model | Check | Result |
|---|---|---|
| Task 2A (submitted) | schedules, closed days, one ramp per festival, payday window, trend, monsoon, Style weeks 10 and 32, recovered never-run orders | all present |
| Task 2A | independent model built in this study | 18,654 m3 against our 18,682 m3 (0.1% apart); Fresh rows within 0.4%, Style within 1.6%, Tech -26% to +41% (random order count) |
| Task 2A | nearest-payday rule | mislabels two February days; no effect on the forecast weeks; fix by counting days since the last payday |
| Task 2A | Style week 15 | not needed (+6.5%, p = 0.58): it is the New Year build-up; harmless |
| Task 2A | error floor | Fresh about 2% (regional swings); Tech high by nature (random order count); our errors are at these floors |
| Task 1 | payday | counts days since the last payday: correct |
| Task 1 | festivals | one ramp for all festivals, but the order's units and volume carry the festival lift directly |
| Task 2B | chilled capacity | unserved chilled demand is about refrigerated stops on the busiest weekdays in Colombo and Gampaha |

**The forecast weeks (30 March to 7 June 2026):**
- **New Year:** the build-up adds 48% to week 15, and week 16 has 4 open days (13 and 14 April closed).
- **Vesak:** the build-up adds 19% to week 18, where 1 May (Vesak and May Day) is closed.
- **Poson:** the (Adhi) Poson build-up adds 14% to week 22.
- **Paydays:** they add 2 to 10% in five weeks.
- **Official holidays missing from the calendar:** Bak Poya, Good Friday, the day after Vesak and Eid al-Adha (28 May). They need no feature.
- **Not in the horizon:** no Style peak week and no February payday.

---

## 8. Should the other spike information go into the model?

**Rule.** A pattern goes into a forecasting model only if it repeats, its timing is known in advance, it improves forecasts on data the model has not seen, and it is stable.

**Out-of-sample check.** The model is fitted on data before 29 September 2025 and forecasts 29 September 2025 to 28 March 2026, with order counts as they happened. That period contains nine missing holidays (six Poya days, Eid al-Fitr, Maha Shivaratri, Independence Day), Ramazan 2026, Style week 10 of 2026 and 27 February 2026. The results are weekly WAPE:

| Version | Fresh | Style | Tech | All |
|---|---|---|---|---|
| A. Our approach | 1.61% | 5.16% | 9.23% | 2.30% |
| B. A + the 42 missing holidays + Ramazan month | 1.59% | 5.14% | 9.52% | 2.29% |
| C. A without the Style peak weeks | 1.61% | 7.54% | 9.23% | 2.60% |
| D. A with the nearest-payday rule (as submitted) | 1.68% | 5.26% | 8.95% | 2.36% |

On the days that matter:

| Days | A | B | C | D |
|---|---|---|---|---|
| Style week 10, 2026 | +0.2% | -1.2% | -26.0% | +0.4% |
| 27 February 2026 | +0.2% | +0.1% | +0.2% | -12.1% |
| Missing holidays and the 3 days before | -0.2% | -0.1% | -0.2% | -0.6% |
| Ramazan 2026 | +0.5% | +0.2% | +0.5% | +0.1% |

**Verdict.**

| Spike information | Decision | Reason |
|---|---|---|
| Calendar festivals, closed days | include (already in) | large, known in advance |
| Style peak weeks 10 and 32 | include (already in) | Style error 7.5% to 5.2%; confirmed in 2026 |
| Payday since the last payday | include (fix) | removes a 12% miss on one February day |
| The 42 missing holidays, Ramazan | exclude | no effect in 79 tests; 0.01-point change out of sample, worse for Tech; each occurs only 2 or 3 times, so coefficients would fit noise |
| Regional swings | exclude; report as uncertainty | no predictor, fade in 3 to 5 days |
| Tech order-count spikes | exclude; forecast the average rate | random |
| The one unexplained week | exclude | one-off; a term for it would fit noise |
| Style week 15 | remove when convenient | not significant; harmless |

**Caveats.** The Style weeks carry a business risk: their cause is unknown, so if the company moves its sale week the model will put the peak in the wrong week. Confirm the dates with the business and check each year. With only two complete years, small holiday effects could still be hidden: rerun the tests as data grows.

---

## 9. Answers for the presentation

The model used the festivals of `calendar.csv`, the Style week rule and the payday window when it was submitted. The holiday tests, the reasons and the out-of-sample check above were done **after** the submission, as validation. Present them that way.

**"Did you capture the other holidays, like Poya days and Ramazan?"**
"Not as features, on purpose. We tested all 42 official Sri Lankan holidays that the calendar does not list, plus the three days before each and the whole Ramazan month: 79 tests, none significant. The same test finds the calendar festivals immediately. We also tried adding them to the model: the forecast stayed the same, within 0.01 points."

**"Then how did you handle holidays?"**
"Two ways. Festivals in the calendar each get their own ten-day build-up, because their effects differ fourfold: New Year adds 92%, Poson 20%. Holidays that close the depots are handled through the operating days: on a closed day no orders are placed, and the data shows those orders are lost, not moved."

**"Why not add all holidays, just to be safe?"**
"Adding a feature is not free. Each holiday occurs two or three times in the history, so its coefficient would mostly be noise. We checked: it did not improve the forecast, and it made Tech slightly worse."

**"Did you find anything the calendar doesn't contain?"**
"Yes. Two Style peak weeks, ISO weeks 10 and 32, lift Style orders by about half every year. We found them from the training data with a fixed rule and confirmed week 10 in 2026. Leaving them out raises the Style error from 5.2% to 7.5%. Week 10 contains International Women's Day, but we cannot prove that is the cause."

**"What can't your model explain?"**
"Short regional swings of about 2% that last a few days, separately in each depot. They are not weather, roads or holidays; we checked rainfall in all 12 districts. Nothing can predict them ten weeks ahead, so they set our error floor of about 2% for Fresh, and our model is at that floor."

**"Any weaknesses you found?"**
"One. Our payday feature used the nearest payday, which mislabels one day in February, when the two paydays are three days apart. It does not affect the forecast weeks, and the fix is to count days since the last payday."

---

## 10. Corrections made during the study

- A first version said no public holiday falls in Style week 32. In 2025 it contained Nikini Poya, which is the calendar's Esala day (8 August). Corrected in the notebook; the conclusion (holidays are not the cause) still holds because the holidays differ from year to year.
- A first explanation said February 2024 was saved "by luck" from the payday flaw. Its paydays were Saturday 24th and Thursday 29th, five days apart, so the rule simply worked. Corrected.
- The Style "Esala effect" of +46% in a model without the Style weeks was mostly week 32; with the weeks it is +13%.

## 11. Open questions

- The cause of Style week 32, and whether week 10 is Women's Day: needs the business's promotions calendar.
- The cause of the regional swings.
- Whether month end is really the private-sector pay day.

## 12. How to reproduce

1. **Data.** The notebook reads the competition data from this repository's `data/` folder when `data/Training Data/deliveries_train.csv` is present, otherwise from the original download (`deep_dive_lib.py`). The file is tracked in this private repository and can be restored with `git checkout -- "data/Training Data/deliveries_train.csv"`.
2. **Notebook.** Run `python -m nbconvert --to notebook --execute --inplace Demand_Deep_Dive.ipynb` in this folder (about 4 minutes).
3. **Validation scripts.** Run in order from `validation/`. Script 2 reads `depot_swings.csv`, which script 1 writes.
   - `1_style_weeks_and_swings.py`: what changes in the Style weeks, and first tests of the swings.
   - `2_weather_paydays_style_edges.py`: weather in Colombo and Kandy, the two paydays, and the edges of the Style weeks.
   - `3_validation.py`: permutation test, 2026 replication, holidays inside the peak weeks, payday checks over the whole calendar, significance of the swings, and weather in all 12 districts.
   - `4_include_or_not.py`: the out-of-sample check of section 8.

   Their outputs are saved in `validation/results/`.
4. **Holiday dates** come from the `holidays` package (Sri Lanka). The Ramazan months used are 11 March to 9 April 2024, 1 to 30 March 2025, and 18 February to 19 March 2026.

## 13. Sources

- 2024 second school term ended 16 August: [Newsfirst](https://english.newsfirst.lk/2024/08/16/second-school-term-ends-today), [Ada Derana](https://adaderana.lk/news/101274/second-school-term-ends-today)
- 2025 second school term ended 7 August: [Ada Derana](https://www.adaderana.lk/news/111266/announcement-commencement-of-third-school-term-); third term began 18 August: [Newsfirst](https://english.newsfirst.lk/2025/08/18/third-school-term-commences-today-in-all-government-and-approved-private-schools)
- Public-sector salaries normally on the 25th: [Newsfirst, May 2021](https://www.newsfirst.lk/2021/05/18/public-sector-salaries-on-21st-may-finance-minister); [Daily News, May 2021](https://www.dailynews.lk/2021/05/18/local/249587/public-sector-salaries-month-may-be-paid-early) (access refused when re-checked)
- Softlogic Women's Day offer, March 2013: [FT](https://www.ft.lk/Lifestyle/softlogic-celebrates-international-womens-day-with-exclusive-deals/8-139682)
- Kandy Esala Perahera dates: [kandyesalaperahera.com, 2025](https://kandyesalaperahera.com/?p=11206), [dates page](https://kandyesalaperahera.com/dates)
- Daily rainfall: [Open-Meteo historical weather archive](https://open-meteo.com/)
- Official public holidays: the `holidays` Python package, Sri Lanka
