import copy, nbformat as nbf
from nbclient import NotebookClient
nb = nbf.read("Task1_Parallel_Model.ipynb", 4)
AUTO = 'DATA = next(p for p in ["../../data/", "../../../data/", "../data/", "data/"] if os.path.exists(p + "Test Data"))'
setup = next(c for c in nb.cells if c.cell_type == "code" and c.source.startswith("import os, sys, time, json"))
assert 'DATA = "../../data/"' in setup.source
setup.source = setup.source.replace('DATA = "../../data/"', AUTO)
setup.source = setup.source.replace('PKG = "../Xception_Task1_MonteCarlo/"',
    'PKG = next(p for p in ["../Xception_Task1_MonteCarlo/", "../"] if os.path.exists(p + "significance_rows.csv"))')
final = nb.cells[-1]
old = 'DATA = "../../data/"                                     # folder that holds "Test Data/"'
assert old in final.source
final.source = final.source.replace(old, AUTO + '   # folder that holds "Test Data/"')
tmp = nbf.v4.new_notebook(cells=[copy.deepcopy(final)], metadata=nb.metadata)
NotebookClient(tmp, timeout=900, kernel_name="python3", resources={"metadata": {"path": "."}}).execute()
ran = tmp.cells[0]
assert not [o for o in ran.outputs if o.output_type == "error"]
final.outputs, final.execution_count = ran.outputs, None
for o in final.outputs:
    if "execution_count" in o: o.execution_count = None
nbf.write(nb, "Task1_Parallel_Model.ipynb"); print("paths fixed, final cell re-run OK")
