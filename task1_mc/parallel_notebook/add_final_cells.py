"""Bring the notebook in line with the booklet's final-notebook rules:
  * model code (preprocessing + training) visible as %%writefile cells at the top
  * a preprocessing section (3b) that shows the features and checks them
  * a FINAL cell that loads the saved models and demonstrates Task 1 + Task 2A inference,
    printing inputs and predictions
New code cells are executed in a fresh kernel (with the cells they depend on) and their
outputs are spliced in, so the 20-minute training run is not repeated."""
import copy, os, re
import nbformat as nbf
from nbclient import NotebookClient

NB = "Task1_Parallel_Model.ipynb"
nb = nbf.read(NB, 4)
assert not any(c.source.startswith("## 1. Model code") for c in nb.cells), "already applied"

mc_src = open(os.path.join("..", "mc_task1.py"), encoding="utf-8").read()
pm_src = open("parallel_model.py", encoding="utf-8").read()

# ------------------------------------------------------------------ 1. renumber sections (+1)
for c in nb.cells:
    if c.cell_type == "markdown":
        c.source = re.sub(r"^## (\d+)\.", lambda m: f"## {int(m.group(1)) + 1}.", c.source)
        c.source = c.source.replace("### 3a.", "### 4a.")

# ------------------------------------------------------------------ 2. model code at the top
code_md = nbf.v4.new_markdown_cell(
    "## 1. Model code (preprocessing + simulator + LightGBM)\n"
    "- `mc_task1.py` → data loading, label construction, feature engineering\n"
    "- `parallel_model.py` → categorical handling, Monte Carlo simulator, LightGBM branch, blending, final model class\n"
    "- Written to disk here so the saved joblib can be loaded anywhere")
code_mc = nbf.v4.new_code_cell("%%writefile mc_task1.py\n" + mc_src)
code_pm = nbf.v4.new_code_cell("%%writefile parallel_model.py\n" + pm_src)
nb.cells[1:1] = [code_md, code_mc, code_pm]

# ------------------------------------------------------------------ 3. preprocessing section 3b
PRE_MD = """### 4b. Preprocessing: features
- Join each order to its route leg, outlet, calendar day, road conditions, traffic hour, service allowance
- Clock times → minutes after midnight
- Route-level features built from the plan only (stop position, load, cumulative planned travel, slack)
- Id-like columns → native LightGBM categoricals (not ordered numbers)
- No day-of-year feature (festival dates move each year → `festival_ramp` instead)
- Only information known before departure; actual times are never inputs"""

PRE_CODE = r'''
fs = feature_sets(use_road=True)["static"]
groups = {
    "outlet & order": (["brand", "district", "depot", "dock_type", "parking_constraint", "mall", "outlet_id",
                        "temp_requirement", "order_units", "order_weight_kg", "order_volume_m3", "service_allowance_min"],
                       "deliveries, outlets.csv, service_allowance.csv"),
    "vehicle": (["vehicle_type", "vehicle_temp", "vehicle_id"], "route legs"),
    "plan & window": (["seq", "n_stops", "seq_frac", "distance_km", "planned_travel_duration_min", "planned_depart_m",
                       "planned_arrival_m", "wo", "wc", "plan_slack", "plan_wait", "route_start_m", "min_slack_before",
                       "plan_slack_next"], "route legs, deliveries"),
    "route load": (["route_order_units", "route_order_volume_m3", "route_order_weight_kg", "cum_units_before",
                    "cum_plan_travel", "cum_allow_before"], "built from the route plan"),
    "traffic & road": (["speed_plan", "exp_travel", "disruption_index", "cum_exp_excess", "monsoon"],
                       "traffic_speed.csv, road_conditions.csv"),
    "calendar": (["dow", "is_weekend", "is_payday", "pay_lag", "pay_lead", "festival_ramp", "is_holiday"], "calendar.csv"),
}
assert sorted(sum((g[0] for g in groups.values()), [])) == sorted(fs), "feature groups out of sync"
x_test = prepare(orders_test, legs_test, ctx)
pd.set_option("display.max_colwidth", 120)
display(pd.DataFrame([{"group": g, "features": len(f), "source": src, "columns": ", ".join(f)}
                      for g, (f, src) in groups.items()]).set_index("group"))
print(f"total features: {len(fs)}  |  categorical: {sum(str(x[c].dtype) == 'category' for c in fs)}"
      f"  |  missing values train / test: {int(x[fs].isna().sum().sum())} / {int(x_test[fs].isna().sum().sum())}")
ACTUAL = ["actual_depart_m", "actual_travel_duration_min", "arrival_m", "leave_outlet_m", "svc", "late"]
print("actual-time / label columns among features:", [c for c in fs if c in ACTUAL] or "none")
x_test[["route_id", "seq", "outlet_id", "planned_depart_m", "planned_arrival_m", "wo", "wc", "plan_slack",
        "cum_plan_travel", "speed_plan", "disruption_index", "is_payday", "festival_ramp"]].head(6)
'''

FINAL_MD = """## 19. Final cell: load saved models → inference (Task 1 + Task 2A)
- Task 1: loads the saved parallel model, predicts one test route, prints inputs and predictions
- Task 2A: loads the Task 2A model if its file is present (set `T2A_PATH`), prints inputs and predictions"""

FINAL_CODE = r'''
import os, sys, joblib, pandas as pd, numpy as np
sys.path.insert(0, os.path.abspath("."))
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
DATA = "../../data/"                                     # folder that holds "Test Data/"

# ======================= TASK 1: service time + P(late) =======================
T1_PATH = next(p for p in ["task1_parallel_model.joblib", "out/task1_parallel_model.joblib"] if os.path.exists(p))
t1_model = joblib.load(T1_PATH)
t1_orders = pd.read_csv(DATA + "Test Data/task1_test_inputs.csv")
t1_legs = pd.read_csv(DATA + "Test Data/route_legs_test.csv")
demo_route = t1_legs.groupby("route_id").size().loc[lambda s: s >= 4].index[0]
o, l = t1_orders[t1_orders.route_id == demo_route], t1_legs[t1_legs.route_id == demo_route]

print(f"TASK 1  ·  model: {T1_PATH}  ·  demo route {demo_route} ({len(l)} stops, {l.date.iloc[0]})")
print("\nINPUTS (planned route legs):")
print(l[["seq", "to_outlet", "brand", "district", "vehicle_id", "distance_km", "planned_depart_time",
         "planned_travel_duration_min", "planned_arrival_time"]].to_string(index=False))
print("\nINPUTS (orders):")
print(o[["delivery_id", "outlet_id", "temp_requirement", "order_units", "order_weight_kg", "order_volume_m3",
         "window_open_time", "window_close_time"]].to_string(index=False))
t1_pred = t1_model.predict(o, l)
t1_fb = t1_model.predict(o, l, use_fallback=True).rename(
    columns={"pred_service_min": "fallback_service_min", "pred_late_prob": "fallback_late_prob"})
print("\nPREDICTIONS:")
print(o[["delivery_id", "outlet_id", "planned_arrival_time", "window_close_time"]].merge(t1_pred, on="delivery_id")
      .merge(t1_fb, on="delivery_id").round({"pred_service_min": 1, "pred_late_prob": 3, "fallback_service_min": 1,
                                               "fallback_late_prob": 3}).to_string(index=False))
t1_all = t1_model.predict(t1_orders, t1_legs)
print(f"\nfull test set: {len(t1_all):,} orders · mean service {t1_all.pred_service_min.mean():.1f} min · "
      f"mean P(late) {t1_all.pred_late_prob.mean():.3f} · flagged late (≥0.5): {(t1_all.pred_late_prob >= .5).sum():,}")

# ======================= TASK 2A: weekly depot demand =======================
T2A_PATH = "task2a_model.joblib"                         # ← set to the Task 2A model file

def predict_task2a(model, rows):
    """← adapt to the Task 2A model's API; must return pred_total_volume_m3 and pred_chilled_volume_m3"""
    out = model.predict(rows)
    return out if isinstance(out, pd.DataFrame) else pd.DataFrame(out, columns=["pred_total_volume_m3", "pred_chilled_volume_m3"])

t2a_rows = pd.read_csv(DATA + "Test Data/task2a_test_inputs.csv")
print("\n" + "=" * 100 + f"\nTASK 2A  ·  model: {T2A_PATH}")
print("\nINPUTS:")
print(t2a_rows.head(6).to_string(index=False))
if os.path.exists(T2A_PATH):
    t2a_pred = predict_task2a(joblib.load(T2A_PATH), t2a_rows)
    print("\nPREDICTIONS:")
    print(pd.concat([t2a_rows.reset_index(drop=True), t2a_pred.reset_index(drop=True)], axis=1).head(12).round(1).to_string(index=False))
else:
    print(f"\n[Task 2A model file '{T2A_PATH}' not found here — add it next to this notebook to run this part]")
'''

i_split = next(i for i, c in enumerate(nb.cells) if c.cell_type == "markdown" and c.source.startswith("## 5. Split"))
pre_md, pre_code = nbf.v4.new_markdown_cell(PRE_MD), nbf.v4.new_code_cell(PRE_CODE.strip())
nb.cells[i_split:i_split] = [pre_md, pre_code]
final_md, final_code = nbf.v4.new_markdown_cell(FINAL_MD), nbf.v4.new_code_cell(FINAL_CODE.strip())
nb.cells += [final_md, final_code]

# ------------------------------------------------------------------ 4. execute the new cells
def idx_md(text):
    return next(i for i, c in enumerate(nb.cells) if c.cell_type == "markdown" and c.source.startswith(text))

deps = [c for c in nb.cells[idx_md("## 2. Setup"): idx_md("## 4. Build the labels") + 2] if c.cell_type == "code"]
run_cells = [code_mc, code_pm] + deps + [pre_code, final_code]
tmp = nbf.v4.new_notebook(cells=[copy.deepcopy(c) for c in run_cells], metadata=nb.metadata)
NotebookClient(tmp, timeout=900, kernel_name="python3", resources={"metadata": {"path": "."}}).execute()
for src_cell, ran in [(code_mc, tmp.cells[0]), (code_pm, tmp.cells[1]), (pre_code, tmp.cells[-2]), (final_code, tmp.cells[-1])]:
    errs = [o for o in ran.outputs if o.output_type == "error"]
    assert not errs, (errs[0].ename, errs[0].evalue)
    src_cell.outputs = ran.outputs
    src_cell.execution_count = None
    for o in src_cell.outputs:
        if "execution_count" in o:
            o.execution_count = None

nbf.write(nb, NB)
print("cells:", len(nb.cells))
for o in final_code.outputs:
    if o.output_type == "stream":
        print(o.text)
