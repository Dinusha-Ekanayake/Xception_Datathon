# Task 1 Notebook Walkthrough

*How our data science team explains part 1 of `Xception_FinalNotebook.ipynb` to the rest of the business.*

---

**What we set out to do.** Before a truck leaves the depot, dispatchers want to know two things about every stop: how long the unloading will take, and whether the truck will arrive after the outlet's delivery window has closed. Our notebook answers both for every planned delivery. It follows the same path we took: understand the data, clean and prepare it, build the model, test it honestly, and compare it with the alternatives.

**Where the data comes from (sections 1–3).** We started from the supplied files: the list of orders, the route legs that record when each truck left, arrived and finished, and reference tables for outlets, the calendar, traffic and road conditions. We kept only what affects arrival and unloading times. Vehicle capacity and the files for the other tasks were left out, because they don't change when a truck arrives or how long it unloads.

**Cleaning the data (section 4.1).** We removed 413 orders that were never dispatched. They have no route and no times, so there's nothing to learn from them. Deferred orders were kept, because they were delivered, just on a later day. We found no duplicate orders, and no trips that cross midnight.

**Building the answers we train on (sections 4.2–4.4).** Neither target existed in the data, so we built them. We matched every order to its route leg, a perfect one-to-one match. Service time starts when the delivery window opens, not when the truck arrives: early trucks simply wait, and waiting isn't unloading. Early trucks spend about 30 minutes at the outlet but only 13 actually unloading. An order is late if the truck arrives after the window closes.

**What the data taught us (sections 4.4–4.8).** Each chart in this part has a short note explaining it, and five findings shaped the model:
- **Delay builds up along the route.** Each drive starts exactly when the last unloading ends, so lateness climbs from 8% at the first stop to almost 80% at the eighth.
- **Late trucks unload more slowly.** They take about 5 minutes longer.
- **Traffic and disruption stretch travel time.** Congestion doubles travel time, and badly disrupted roads triple it.
- **Paydays and festivals slow unloading.**
- **Every outlet has its own pace.** Even outlets with the same kind of loading dock unload at very different speeds.

**Preparing the inputs (section 4.9).** We turned these findings into 47 inputs, all known before the truck leaves: the route plan, the outlet, the order size, traffic, road conditions and the calendar. Outlet and vehicle IDs are treated as names, not numbers. We left out the day of the year, because festivals move each year. A check confirms that this step-by-step preparation exactly matches what the final model uses.

**Building the model (section 5).** Because delays carry from stop to stop, we built a simulator that replays each route 500 times, using three small learned models for departure delay, travel and unloading. Next to it, a standard LightGBM model learns the same answers directly from the inputs. The final prediction blends the two. We kept the last six weeks of data aside as a holdout that no model ever trained on.

**Training the model (section 6).** We chose the blend weights using only predictions on time periods each model hadn't seen: 50/50 for lateness and 55/45 for service time. The training curves show the error on unseen data levelling off and never rising again, so the model isn't memorising its training data. We also trained a backup version that works without road-condition data, for times when that data isn't available yet.

**Testing it (section 7).** On the six unseen weeks:
- the average service-time error was **3.72 minutes**;
- **94.5%** of late/on-time calls were correct;
- **488 of 678** late deliveries were caught, with **95** false alarms.

When the model says "50% chance of being late", about half of those deliveries really are late, so dispatchers can read the numbers as they are. A replay of one real route shows exactly what the model sees: early stops are safe, and risk builds stop by stop.

**Comparing with alternatives (section 8).** We compared our model with four alternatives on the same six weeks:
- **A simple history-based baseline:** our model cut false alarms from 368 to 95 and service error from 5.2 to 3.7 minutes.
- **A single LightGBM and our earlier sequential design:** our model matches or beats both.
- **A heavier three-library model:** it scored slightly higher. Statistical tests show its lead on late/on-time calls isn't significant, and on service time it's about 3 seconds per delivery. It has a small real edge on probability quality. We chose our simpler model, because it needs one library instead of three and is easier to explain and run.

**The final result (section 9, and part 4 of the notebook).** The final model was retrained on all the data and saved as one file. It predicts all 5,014 test orders in about 11 seconds, and a single route in a fraction of a second. These predictions are in `submissions/submission_task1.csv`. The last cell of the notebook loads the saved model and prints a real route's inputs next to its predictions, so anyone can see it working.
