"""
MARFL: Multi-Aggregation Robust Federated Learning.

A dynamic multi-stage federated aggregation algorithm that implements:
    - Temporal axis (inter-round): Phase transition from strict Ag. Rob
      to combined Ag. Seq/Combinada at a configurable training fraction.
    - Spatial axis (intra-round): 3-stage cascading filter pipeline
      (Krum macro filter → Trimmed Mean micro → Cosine momentum).
"""
from marfl.config import MARFLConfig
from marfl.aggregator import (
    marfl_aggregate,
    set_marfl_config,
    set_marfl_round,
    reset_momentum,
    get_state,
)
from marfl.pipeline import (
    combined_pipeline_f,
    krum_macro_filter_f,
    trimmed_mean_micro_f,
    momentum_inertial_f,
)
from marfl.phases import (
    default_config,
    aggressive_config,
    relaxed_config,
)
