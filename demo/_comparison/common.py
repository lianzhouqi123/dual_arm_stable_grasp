"""Shared task metadata and JSON utilities for the active three-method experiment."""
from demo._ablation_b.paths import read_json, write_json

METHODS = ('B0', 'LIU', 'CARRIERO')
LABELS = {'B0': 'Proposed', 'LIU': 'Liu', 'CARRIERO': 'Carriero'}
EXPERIMENT = 'B0_PUBLISHED_COMMON_B_TASK_V1'
PHASES = {'circle': (17000, 25000), 'disturbance': (26000, 32000)}
