"""Render every new chart before the full notebook run.
EDA charts: real data (notebook sections 1-4 executed with the new chart code).
Model charts: stand-in data with the same shapes/names as the notebook variables."""
import os, re
import matplotlib
matplotlib.use("Agg")
import numpy as np, pandas as pd
import nbformat as nbf
from charts_v2 import STYLE, CHARTS

nb = nbf.read("Task1_Parallel_Model.ipynb", 4)
stop = next(i for i, c in enumerate(nb.cells) if c.cell_type == "markdown" and c.source.startswith("## 5."))
g = {"__name__": "__main__"}
for c in nb.cells[:stop]:
    if c.cell_type != "code":
        continue
    src = c.source
    if src.startswith("SURF, INK"):
        src = STYLE
    m = re.search(r'savefig\("([^"]+)"\)', src)
    if m and m.group(1) in CHARTS:
        src = CHARTS[m.group(1)]
    exec(compile(src, "<cell>", "exec"), g)
    if src.startswith("import os, sys"):
        g["OUT"] = "out_test/"; os.makedirs("out_test", exist_ok=True)
print("EDA charts rendered")

# ---------------- stand-ins for the model section
rng = np.random.default_rng(0)
grid = np.round(np.linspace(0, 1, 21), 2)
g["search_weights"] = lambda oof, a, b: (0.5, 0.55, pd.DataFrame({"simulator_share": grid,
                                                                  "late_logloss": 0.1475 + 0.02 * (grid - 0.5) ** 2,
                                                                  "service_MAE": 3.99 + 0.06 * (grid - 0.55) ** 2}))
g["oof"], g["dev"] = None, pd.DataFrame({"late": [0], "svc": [1.0]})
def curve(n, a, b, c):
    it = np.arange(1, n + 1)
    return {"train": list(a * np.exp(-it / 60) + b - it * 1e-5 * b), "validation": list(a * np.exp(-it / 60) + b * 1.3),
            "holdout": list(a * np.exp(-it / 60) + b * c)}
g["curves"] = {"LightGBM: P(late)  [log-loss]": (curve(1072, .3, .11, 1.15), 536),
               "LightGBM: service, L2  [MSE]": (curve(896, 180, 25, 1.5), 448),
               "LightGBM: service, L1  [MAE]": (curve(2112, 4, 3.3, 1.17), 1056),
               "Simulator: travel time  [MSE, log]": (curve(415, .07, .028, 1.18), 115),
               "Simulator: service time  [MSE, log]": (curve(500, .17, .057, 1.17), 199)}
g["fit_tab"] = pd.DataFrame({"service MAE (min)": [3.546, 3.994, 3.718], "late log-loss": [0.125, 0.1475, 0.1315]},
                            index=["train (seen data)", "cross-validation (unseen blocks)", "holdout (unseen future)"])
g["steps"] = pd.DataFrame({"avg service error (min)": [3.725, 3.748, 3.718], "late log-loss": [0.138, 0.133, 0.1315]},
                          index=["simulator alone", "LightGBM alone", "parallel (final)"])
n = 5173
yl = (rng.random(n) < .13).astype(int); p = np.clip(yl * .8 + rng.random(n) * .3, 0, 1)
g["p_hold"] = pd.DataFrame({"late": p, "raw_late": p}); g["yh_l"] = yl; g["USE_ISO"] = False; g["FINAL"] = "parallel (final)"
g["hold"] = pd.DataFrame({"x": range(n)})
g["comp"] = pd.DataFrame({"avg service error (min)": [5.235, 3.748, 3.803, 3.664, 3.718],
                          "service within ±5 min (%)": [68.9, 77.0, 76.96, 77.67, 76.92],
                          "late/on-time correct (%)": [85.8, 94.49, 94.43, 94.63, 94.49], "false alarms": [368, 102, 91, 89, 95]},
                         index=["Statistical baseline", "Single LightGBM", "Sequential (simulator → LightGBM)",
                                "2-pipeline blend (heaviest)", "PARALLEL (ours)"])
names = ["avg service error (min)", "service within ±5 min (pts)", "late/on-time correct (pts)", "late caught (pts of late)", "late log-loss"]
g["boots"] = {k: (rng.normal(mu, sd, 10000), m) for k, mu, sd, m in
              zip(names, [.053, .75, .13, .15, .006], [.017, .24, .16, 1, .0018], [1, 1, 1, 1, None])}
g["htab"] = pd.DataFrame({"verdict": ["significant, but inside the ±1 margin (negligible)", "significant", "not significant",
                                      "not significant", "significant"], "p-value": [.002, .002, .443, .929, .0002]}, index=names)

class FakeSim:
    def simulate(self, route, keep_draws_for):
        wc = np.array([450, 465, 465, 480, 480, 480.])
        planned = np.array([400, 425, 445, 465, 480, 500.])
        arr = planned[:, None] + np.cumsum(rng.normal(12, 8, (6, 500)), axis=0)
        return None, {keep_draws_for[0]: dict(arrivals=arr, seq=np.arange(6), wo=wc - 150, wc=wc, planned=planned)}
g["sim_dev"] = FakeSim()
g["hold"] = pd.DataFrame({"route_id": ["R1"] * 6, "seq": range(6), "late": [0, 0, 0, 1, 1, 1], "brand_i": [0] * 6,
                          "arrival_m": [405, 440, 462, 485, 500, 520.]})
for name in ["02_weight_search.png", "03_training_curves.png", "04_overfitting_check.png", "05_error_reduction_steps.png",
             "08_model_comparison.png", "09_hypothesis_test.png", "07_route_simulation.png"]:
    exec(compile(CHARTS[name], name, "exec"), g)
g["hold"] = pd.DataFrame({"x": range(n)}, index=range(n))
exec(compile(CHARTS["06_calibration.png"], "06", "exec"), g)
print("model charts rendered:", sorted(os.listdir("out_test")))
