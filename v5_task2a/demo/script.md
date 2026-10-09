# Demo scripts and pictures

For the video editor: `Editor_Guide_One_Minute.pdf` has one page per picture of the one-minute story below, with what each picture means and how to show it.

Every picture also exists with a black background in `dark/`, under the same file name (the two full Task 2B flow charts are `Task_2B_highlevel_architecture.png` and `Task_2B_technical_flow_diagram.png` there).

## The one-minute story (both models, six pictures)

108 words. Spoken calmly it takes about 55 seconds. The picture changes while the voice continues.

| # | Time | Picture | What to say |
|---|---|---|---|
| 1 | 0:00 to 0:09 | `02_what_moves_demand.png` | "First, the forecast. Shops order on fixed days, and the size of an order follows the calendar: festivals, payday and the weekday." |
| 2 | 0:09 to 0:21 | `03_model_flow.png` | "So our model lists every order expected in the next ten weeks, predicts its size with a linear regression, and adds them up." |
| 3 | 0:21 to 0:30 | `05_results.png` | "Of eleven approaches we tested, it had the lowest error: three percent." |
| 4 | 0:30 to 0:39 | `2B_01_setup.png` | "Second, the busy day. Eighty-five orders, twenty-eight vehicles, and only four refrigerated trucks." |
| 5 | 0:39 to 0:51 | `2B_02_goals_limit.png` | "We solve the goals in order: no shop waits two days, then the most orders. No plan can deliver more than seventy-nine. Ours delivers seventy-seven." |
| 6 | 0:51 to 1:00 | `2B_05_check_explain.png` | "It passes both rule checkers, and every postponed order has a stated reason." |

The sections below are longer versions for Task 2A alone, for use if more time is given.

## Task 2A alone in one minute (four pictures)

About 56 seconds at a normal speaking pace (127 words, about 135 words per minute). Four pictures is the most that stays readable in one minute: each is on screen for about 15 seconds.

| # | Time | Picture | What to say | Point at |
|---|---|---|---|---|
| 1 | 0:00 to 0:14 | `02_what_moves_demand.png` | "Waypoint needs weekly order volume ten weeks ahead. In the data we found that the size of an order follows the calendar: festivals, payday and the weekday. And outlets order on fixed days." | Panels b, c, then d |
| 2 | 0:14 to 0:33 | `03_model_flow.png` | "So our model works from single orders. It learns when each outlet orders, and how big an order is, with a linear regression on the calendar. Then it lists every order expected in the next ten weeks, predicts its size, and adds them up." | Boxes 2a and 2b, then 3 and 4 |
| 3 | 0:33 to 0:47 | `05_results.png` | "We tested eleven approaches the same way, each fitted only on past orders. Ours had the lowest error: three percent on total volume and two percent on chilled." | The top green bar |
| 4 | 0:47 to 0:58 | `06_confirmation.png` | "On later weeks the error stayed near three percent. A simpler daily model comes close, and Tech stays hard for every approach." | The first row, then the third |

After this minute a listener should know four things: what is forecast, what drives it, how the model uses that, and how well it works.

## Longer version (six pictures)

Length: about 1 minute 45 seconds at a normal speaking pace (230 words, about 135 words per minute). The order follows how we worked: problem, what we found in the data, the model that follows from it, how we tested it, the result, the limit.

| # | Time | Picture | What to say | Point at |
|---|---|---|---|---|
| 1 | 0:00 to 0:15 | `01_weekly_series.png` | "Waypoint has to plan vehicles, drivers and cold storage ten weeks ahead. So we forecast weekly order volume for two depots and three brands. Fresh is eighty-four percent of the volume, and every series has sudden spikes." | The spikes in the Fresh panels |
| 2 | 0:15 to 0:37 | `02_what_moves_demand.png` | "Before choosing a model, we asked what causes those spikes. Three things stood out. Before a festival, orders are a quarter to a third larger, and festivals move between years. Orders also grow around payday. And outlets order on fixed weekdays, so when an order comes is almost known in advance." | Panel b, then c, then d |
| 3 | 0:37 to 0:57 | `03_model_flow.png` | "That shaped our model. From the history we learn when each outlet orders, and how big an order is, using a linear regression on the calendar. Then we list every order expected in the next ten weeks, predict its size, and add them up." | Boxes 2a and 2b, then 3 and 4 |
| 4 | 0:57 to 1:12 | `04_evaluation_design.png` | "To judge it fairly, every model was fitted only on orders before its forecast start, at fifteen starting points through 2025. Later weeks were kept aside to check the choice." | Blue bars, then orange and green |
| 5 | 1:12 to 1:35 | `05_results.png` | "We compared eleven approaches, from simple averages to gradient boosted trees. Our model had the lowest error: three percent on total volume and two percent on chilled. A simpler daily regression came close, and boosted trees with the same information did worse." | Top green bar, then the violet and orange bars below it |
| 6 | 1:35 to 1:50 | `06_confirmation.png` | "On the later weeks the error stayed at about three percent. Its weak spot is Tech, three percent of the volume, which no approach forecast well." | The first row: blue and orange dots side by side |

## If only 90 seconds are available

Leave out picture 4 and its two sentences. In picture 5, add after the first sentence: "each fitted only on past orders." That brings the segment to about 1 minute 30 seconds.

## The figures behind each sentence

| Sentence | Source in the notebook |
|---|---|
| Fresh is 84% of the volume | Step 2, table under the chart |
| Orders a quarter to a third larger before a festival | Step 3, panel b: Fresh +27%, Style +38% on a full festival ramp |
| Orders grow around payday | Step 3, panel c: Fresh +13% |
| Outlets order on fixed weekdays | Step 3, panel d |
| Fifteen starting points through 2025 | Step 4 |
| Eleven approaches; 3% total, 2% chilled | Step 6: 3.03% and 2.07% on the selection origins |
| Daily regression close; boosted trees worse | Step 6: 3.28% and 4.78% |
| About 3% on the later weeks | Step 10: 3.18% on the test origins, 2.99% on the latest six weeks |
| Tech is the weak spot | Step 6, panel c: about 30% error for every candidate |

## Notes for recording

- Speak the numbers as rounded figures; the exact ones are on the slide.
- Pictures 1, 2, 4, 5 and 6 are taken unchanged from the executed notebook. Picture 3 is drawn for the demo.
- The narration should be recorded by a team member.
