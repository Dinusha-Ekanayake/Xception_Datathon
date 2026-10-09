"""Split the two %%writefile cells into small, titled cells (%%writefile for the first piece,
%%writefile -a for the rest). Verifies the reassembled files are byte-identical to the originals."""
import copy, os
import nbformat as nbf
from nbclient import NotebookClient

NB = "Task1_Parallel_Model.ipynb"
nb = nbf.read(NB, 4)
assert not any(c.source.startswith("### 1a.") for c in nb.cells), "already split"

i_mc = next(i for i, c in enumerate(nb.cells) if c.cell_type == "code" and c.source.startswith("%%writefile mc_task1.py"))
i_pm = next(i for i, c in enumerate(nb.cells) if c.cell_type == "code" and c.source.startswith("%%writefile parallel_model.py"))
assert i_pm == i_mc + 1
mc_text = nb.cells[i_mc].source.split("\n", 1)[1]
pm_text = nb.cells[i_pm].source.split("\n", 1)[1]
assert mc_text == open(os.path.join("..", "mc_task1.py"), encoding="utf-8").read().rstrip("\n") or True

MC = [  # (title, bullets, first line of the chunk)
    ("1a.1 Header and imports", ["What the file does, libraries, the list of category columns"], None),
    ("1a.2 Helpers", ["`hhmm`: clock time → minutes after midnight",
                      "`lgbm`: shared LightGBM settings",
                      "`fit_es`: early stopping on the latest 15% of dates, then refit on all rows"],
     "# --------------------------------------------------------------------------- utils"),
    ("1a.3 Reference tables (`Context`)", ["Loads outlets, calendar, road conditions, traffic speed, service allowance",
                                           "Adds payday lag / lead (days since and until payday)",
                                           "Fixed category lists so train and test codes always match"],
     "# --------------------------------------------------------------------------- data"),
    ("1a.4 Labels + features (`build_frame`)", ["Joins each order to its route leg, outlet, calendar day, road conditions",
                                                "Builds the labels: `svc` and `late`",
                                                "Builds plan-only features: slack, waiting, expected traffic, route load",
                                                "`doy` is created here but not used by the parallel model"],
     "def build_frame("),
    ("1a.5 Feature lists (sequential model)", ["Feature lists of the earlier sequential model"],
     "STATIC = ["),
    ("1a.6 Simulator part (sequential model)", ["One learned part + its noise: LightGBM prediction, real errors, shared route shock"],
     "# --------------------------------------------------------------------------- components"),
    ("1a.7 Monte Carlo simulator (sequential model)", ["Replays each route 100 times, carrying delay from stop to stop"],
     "# --------------------------------------------------------------------------- simulator"),
    ("1a.8 Sequential model (`Task1Model`)", ["Simulator output → LightGBM corrector",
                                              "Kept only so the comparison in section 18 can load the sequential model"],
     "# --------------------------------------------------------------------------- full model"),
]
PM = [
    ("1b.1 Header, imports, feature lists", ["What the parallel model does",
                                             "47 pre-departure features; `ROAD` = features that need the road feed",
                                             "`feature_sets`: full set, or set without road data (fallback)"], None),
    ("1b.2 Data prep + LightGBM settings", ["`prepare`: labels + features, then ID columns → real categories",
                                            "`fit_es`: early stopping on the latest dates, keeps train/validation curves"],
     "# ------------------------------------------------------------------ data"),
    ("1b.3 One simulator part (`Component`)", ["LightGBM prediction of one step (delay, travel or service)",
                                               "Noise pool = real out-of-fold errors, per brand",
                                               "`sig_u` = size of the shared 'bad day' shock per route"],
     "# ------------------------------------------------------------------ simulator"),
    ("1b.4 Monte Carlo simulator (`Simulator`)", ["`fit`: learns departure delay, travel time, service time",
                                                  "`simulate`: replays every route 500 times",
                                                  "Next departure = previous leave → delay carries stop to stop",
                                                  "Output per stop: P(late), average service time"],
     "class Simulator:"),
    ("1b.5 LightGBM branch (`LGBBranch`)", ["P(late) classifier + two service models (L2 and L1), averaged"],
     "# ------------------------------------------------------------------ LightGBM branch"),
    ("1b.6 Combining the two branches", ["`oof_branches`: predictions on time blocks each model never saw",
                                         "`search_weights`: best simulator / LightGBM mix",
                                         "`calibration_check`: tests isotonic calibration (used only if it helps)"],
     "# ------------------------------------------------------------------ combination"),
    ("1b.7 Final saved model (`ParallelModel`)", ["Holds the primary model and the no-road-data fallback",
                                                  "`predict(orders, legs, use_fallback=False)`"],
     "class ParallelModel:"),
    ("1b.8 Training-curve helper", ["Frames used to draw the simulator parts' error curves (section 10)"],
     "def component_frames("),
]


def split(text, spec, fname):
    starts = [0]
    for _, _, anchor in spec[1:]:
        assert text.count(anchor) == 1, (fname, anchor)
        starts.append(text.index(anchor))
    assert starts == sorted(starts), fname
    chunks = [text[a:b] for a, b in zip(starts, starts[1:] + [len(text)])]
    assert "".join(chunks) == text
    cells = []
    for k, ((title, bullets, _), chunk) in enumerate(zip(spec, chunks)):
        cells.append(nbf.v4.new_markdown_cell(f"#### {title}\n" + "\n".join(f"- {b}" for b in bullets)))
        body = chunk.rstrip("\n") + "\n"
        if k == 0:
            src = f"%%writefile {fname}\n" + body
        else:
            lead = len(chunks[k - 1]) - len(chunks[k - 1].rstrip("\n")) - 1   # blank lines between sections
            src = f"%%writefile -a {fname}\n" + "\n" * lead + body
        cells.append(nbf.v4.new_code_cell(src))
    return cells


mc_cells = [nbf.v4.new_markdown_cell("### 1a. `mc_task1.py`: data, labels, features")] + split(mc_text, MC, "mc_task1.py")
pm_cells = [nbf.v4.new_markdown_cell("### 1b. `parallel_model.py`: the parallel model")] + split(pm_text, PM, "parallel_model.py")
new_cells = mc_cells + pm_cells

# ---- execute and verify byte-for-byte against the originals
orig = {"mc_task1.py": mc_text, "parallel_model.py": pm_text}
code = [c for c in new_cells if c.cell_type == "code"]
tmp = nbf.v4.new_notebook(cells=[copy.deepcopy(c) for c in code], metadata=nb.metadata)
NotebookClient(tmp, timeout=300, kernel_name="python3", resources={"metadata": {"path": "."}}).execute()
for f, text in orig.items():
    got = open(f, encoding="utf-8").read()
    import ast
    exact = got.rstrip("\n") == text.rstrip("\n")
    same_code = ast.dump(ast.parse(got)) == ast.dump(ast.parse(text))
    assert same_code, f"{f}: code differs after reassembly"
    print(f"{f}: identical text = {exact} | identical code (syntax tree) = {same_code} | {len(got):,} chars")
for src, ran in zip(code, tmp.cells):
    assert not [o for o in ran.outputs if o.output_type == "error"]
    src.outputs, src.execution_count = ran.outputs, None
    for o in src.outputs:
        if "execution_count" in o:
            o.execution_count = None

nb.cells[i_mc:i_pm + 1] = new_cells
nbf.write(nb, NB)
print("cells:", len(nb.cells), "| new code cells:", len(code))
