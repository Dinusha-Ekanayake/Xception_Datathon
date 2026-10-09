"""Final cell: demo a route that has both safe and risky stops; re-run only that cell."""
import copy
import nbformat as nbf
from nbclient import NotebookClient

nb = nbf.read("Task1_Parallel_Model.ipynb", 4)
c = nb.cells[-1]
lines = c.source.split("\n")
out = []
for ln in lines:
    if ln.startswith("demo_route = "):
        out += ['t1_all = t1_model.predict(t1_orders, t1_legs)                       # whole test set',
                'risk = t1_orders[["delivery_id", "route_id"]].merge(t1_all, on="delivery_id").groupby("route_id").pred_late_prob',
                'size = t1_legs.groupby("route_id").size()',
                'demo_route = (risk.max() - risk.min()).loc[size[size >= 4].index].idxmax()   # route with safe AND risky stops']
    elif ln == "t1_all = t1_model.predict(t1_orders, t1_legs)":
        continue                                                          # already computed above
    else:
        out.append(ln.replace('print(o[["delivery_id", "outlet_id", "temp_requirement"',
                              'print(o.sort_values("seq_in_route")[["delivery_id", "outlet_id", "seq_in_route", "temp_requirement"')
                     .replace('print(o[["delivery_id", "outlet_id", "planned_arrival_time", "window_close_time"]]',
                              'print(o.sort_values("seq_in_route")[["delivery_id", "outlet_id", "seq_in_route", "planned_arrival_time", "window_close_time"]]'))
c.source = "\n".join(out)
assert c.source.count("t1_all = t1_model.predict") == 1 and "idxmax()" in c.source and c.source.count("sort_values") == 2

tmp = nbf.v4.new_notebook(cells=[copy.deepcopy(c)], metadata=nb.metadata)
NotebookClient(tmp, timeout=900, kernel_name="python3", resources={"metadata": {"path": "."}}).execute()
ran = tmp.cells[0]
errs = [o for o in ran.outputs if o.output_type == "error"]
assert not errs, (errs[0].ename, errs[0].evalue)
c.outputs, c.execution_count = ran.outputs, None
for o in c.outputs:
    if "execution_count" in o:
        o.execution_count = None
nbf.write(nb, "Task1_Parallel_Model.ipynb")
for o in c.outputs:
    if o.output_type == "stream":
        print(o.text)
pre = next(x for x in nb.cells if x.cell_type == "code" and x.source.startswith("fs = feature_sets"))
print("3b outputs:", [o.output_type for o in pre.outputs])
for o in pre.outputs:
    if o.output_type == "stream":
        print(o.text)
