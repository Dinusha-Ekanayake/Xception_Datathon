"""Final Task 1 model package. See ../TASK1_FINAL_MODEL.md.

Task1PipelineB      FINAL model: fixed route simulator + 4 LightGBM models, with an automatic no-road fallback.
Task1SimulatorModel alternative: the fixed route simulator alone (artifacts/alternative_simulator_only/).
"""
from .pipeline_b import Task1PipelineB, VERSION
from .model import Task1SimulatorModel
