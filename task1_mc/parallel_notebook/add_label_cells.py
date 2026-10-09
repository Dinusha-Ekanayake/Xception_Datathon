"""Insert the label-construction reasoning (bullets) + verification cell into section 3 of the
notebook. The new code cell is executed in a fresh kernel together with the cells it depends on
(setup, load data, build labels); its outputs are then spliced into the executed notebook."""
import copy
import nbformat as nbf
from nbclient import NotebookClient

NB = "Task1_Parallel_Model.ipynb"

MD = r"""### 3a. Label construction: reasoning

**Neither target is in the input table → both are built from the route records**

**Step 1: Link each order to its route leg**
- Key: `route_id` + `seq_in_route` ↔ `route_id` + `seq`
- Booklet: each dispatched order "match[es] exactly one route leg"
- Actual times (arrival, leave) exist only in the route-leg file

**Step 2: Which orders get a label**
- `attempted` → labelled
- `deferred` → labelled, on the day it actually ran (`dispatch_date`)
- `not_run` → no label (never delivered, no arrival or leave time)

**Step 3: Service time**
- Booklet: a vehicle that arrives early "waits until the window opens"
- Waiting ≠ handling → handling starts at the later of arrival and window open
- **`service_min = leave_outlet_time − max(arrival_time, window_open_time)`**
- Rejected: `leave − arrival` → includes idle waiting for early trucks

**Step 4: Late**
- Booklet: lateness = "arrival after the window closes"
- **`late = 1 if arrival_time > window_close_time else 0`**
- Arrival exactly at closing time → on time (the window has not closed yet)
- Rejected: leave after close → measures end of unloading, not arrival
- Rejected: later than planned → measures plan slippage, not lateness

**Step 5: No leakage**
- Actual times → used only for labels and to train the simulator's parts
- Prediction inputs → planned times, window, order size, calendar, traffic, road conditions
- `delivery_id`, `route_id` → never used as features (new for every order)"""

CODE = r'''
hm = lambda s: s.str.slice(0, 2).astype(float) * 60 + s.str.slice(3, 5).astype(float)
j = orders_train[orders_train.route_id.notna()].merge(
    legs_train, left_on=["route_id", "seq_in_route"], right_on=["route_id", "seq"], how="outer", indicator=True,
    suffixes=("", "_leg"))
both = j[j._merge == "both"]
arr, leave = hm(both.arrival_time), hm(both.leave_outlet_time)
wo, wc = hm(both.window_open_time), hm(both.window_close_time)
early = arr < wo
dwell, svc_lbl, wait = leave - arr, leave - np.maximum(arr, wo), (wo - arr)
mw = both.merge(ctx.outlets[["outlet_id", "mall_window"]], on="outlet_id").dropna(subset=["mall_window"])
st = orders_train.dispatch_status

checks = [
    ("Step 1", "orders matched to exactly one leg", f"{(j._merge == 'both').sum():,} of {orders_train.route_id.notna().sum():,}"),
    ("Step 1", "legs with no order / orders with no leg", f"{(j._merge == 'right_only').sum()} / {(j._merge == 'left_only').sum()}"),
    ("Step 1", "leg outlet = order outlet", f"{100 * (both.outlet_id == both.to_outlet).mean():.0f}%"),
    ("Step 1", "leg date = order dispatch_date", f"{100 * (both.date == both.dispatch_date).mean():.0f}%"),
    ("Step 2", "attempted / deferred / not_run", f"{(st == 'attempted').sum():,} / {(st == 'deferred').sum():,} / {(st == 'not_run').sum():,}"),
    ("Step 2", "not_run orders with a route (should be 0)", f"{orders_train[st == 'not_run'].route_id.notna().sum()}"),
    ("Step 2", "labelled orders", f"{len(both):,}"),
    ("Step 2", "mall window = delivery window", f"{100 * (mw.mall_window == mw.window_open_time + '-' + mw.window_close_time).mean():.0f}%"),
    ("Step 3", "early arrivals (before window opens)", f"{early.sum():,} ({100 * early.mean():.1f}%)"),
    ("Step 3", "early: median wait", f"{wait[early].median():.0f} min"),
    ("Step 3", "early: median dwell (leave − arrival)", f"{dwell[early].median():.0f} min"),
    ("Step 3", "early: median service (our label)", f"{svc_lbl[early].median():.0f} min"),
    ("Step 3", "on-time arrivals: median service", f"{svc_lbl[~early].median():.0f} min"),
    ("Step 3", "corr(dwell, wait) on early arrivals", f"{np.corrcoef(dwell[early], wait[early])[0, 1]:.2f}"),
    ("Step 3", "corr(service label, wait) on early arrivals", f"{np.corrcoef(svc_lbl[early], wait[early])[0, 1]:.2f}"),
    ("Step 3", "vehicles leaving before the window opened", f"{(leave < wo).sum()}"),
    ("Step 3", "service ≤ 0 min / minimum", f"{(svc_lbl <= 0).sum()} / {svc_lbl.min():.0f} min"),
    ("Step 4", "late: arrival > window close", f"{100 * (arr > wc).mean():.2f}%"),
    ("Step 4", "arrival exactly at close → on time", f"{(arr == wc).sum()} orders"),
    ("Step 4", "rejected: leave > window close", f"{100 * (leave > wc).mean():.2f}%"),
    ("Step 4", "rejected: arrival > planned arrival", f"{100 * (arr > hm(both.planned_arrival_time)).mean():.2f}%"),
    ("Step 5", "test files contain actual times?", str(any(c in legs_test.columns for c in ["arrival_time", "leave_outlet_time"]))),
    ("Step 5", "test delivery_ids seen in training", f"{orders_test.delivery_id.isin(orders_train.delivery_id).sum()}"),
]
pd.DataFrame(checks, columns=["step", "check", "result"]).set_index(["step", "check"])
'''


def find(nb, text):
    return next(i for i, c in enumerate(nb.cells) if c.cell_type == "markdown" and c.source.startswith(text))


# ---- run the new cell in a fresh kernel with the cells it depends on
nb = nbf.read(NB, 4)
i3, i4 = find(nb, "## 3."), find(nb, "## 4.")
assert not any(c.source.startswith("### 3a.") for c in nb.cells), "already inserted"
deps = [c for c in nb.cells[: find(nb, "## 3.") + 2] if c.cell_type == "code"]   # setup, style, load, build labels
tmp = nbf.v4.new_notebook(cells=[copy.deepcopy(c) for c in deps] + [nbf.v4.new_code_cell(CODE.strip())],
                          metadata=nb.metadata)
NotebookClient(tmp, timeout=600, kernel_name="python3", resources={"metadata": {"path": "."}}).execute()
new_code = tmp.cells[-1]
assert not any(o.output_type == "error" for o in new_code.outputs), new_code.outputs
new_code.execution_count = None
for o in new_code.outputs:
    if "execution_count" in o:
        o.execution_count = None

# ---- splice into the executed notebook, just before section 4
nb.cells[i4:i4] = [nbf.v4.new_markdown_cell(MD), new_code]
nbf.write(nb, NB)
print("inserted at cell", i4, "| outputs:", len(new_code.outputs))
print(new_code.outputs[0]["data"]["text/plain"])

# ---- keep the builder in sync for future full re-runs
src = open("build_notebook.py", encoding="utf-8").read()
if "3a. Label construction" not in src:
    anchor = '# ------------------------------------------------------------------------------------------\nH("## 4. Split the data")'
    assert anchor in src
    add = ('H(' + repr(MD) + ')\nC(r\'\'\'' + CODE + '\'\'\')\n\n')
    src = src.replace(anchor, add + anchor)
    open("build_notebook.py", "w", encoding="utf-8").write(src)
    print("build_notebook.py updated")
