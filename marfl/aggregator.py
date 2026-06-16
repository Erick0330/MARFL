"""
MARFL Aggregator Module.

Provides the @aggregate_weights-decorated function that plugs directly
into the FLEX training loop via pool.aggregators.map(marfl_aggregate).

Implements the two-phase temporal axis:
    - Phase 1 (0% - transition): Multi-Krum strict ("Ag. Rob")
    - Phase 2 (transition - 100%): Combined 3-stage pipeline ("Ag. Seq/Combinada")
"""
from copy import deepcopy

from flex.pool.aggregators import set_tensorly_backend
from flex.pool.decorators import aggregate_weights
from flexclash.pool.defences import (
    compute_distance_matrix,
    krum_criteria,
    median_f,
)
from marfl.config import MARFLConfig
from marfl.pipeline import combined_pipeline_f


# Module-level state to track current round and configuration.
# This is necessary because @aggregate_weights decorated functions
# receive only (list_of_weights, *args, **kwargs) and we need
# round information to determine the active phase.
_marfl_state = {
    "config": MARFLConfig(),
    "current_round": 0,
    "momentum_buffer": None,
}


def set_marfl_config(config: MARFLConfig):
    """Set the MARFL configuration. Call before starting training."""
    _marfl_state["config"] = config
    _marfl_state["momentum_buffer"] = None
    _marfl_state["current_round"] = 0


def set_marfl_round(current_round: int):
    """Update the current round number. Call at the start of each round."""
    _marfl_state["current_round"] = current_round


def reset_momentum():
    """Reset the momentum buffer (e.g., for a fresh experiment)."""
    _marfl_state["momentum_buffer"] = None


def get_state():
    """Return the current MARFL state (for inspection/debugging)."""
    return _marfl_state


def _multikrum_strict_f(list_of_weights: list, f: int, m: int) -> list:
    """Multi-Krum strict aggregation (undecorated).

    Selects the m clients closest to the cluster center by Krum score,
    then aggregates them with coordinate-wise median.

    This reproduces the logic of flexclash.pool.defences.multikrum
    but without the @aggregate_weights decorator.
    """
    distance_matrix = compute_distance_matrix(list_of_weights)
    m_effective = min(m, len(list_of_weights))
    pairs = krum_criteria(distance_matrix, f, m_effective)
    selected_weights = [list_of_weights[i] for i, _ in pairs]
    return median_f(selected_weights)


@aggregate_weights
def marfl_aggregate(list_of_weights: list) -> list:
    """MARFL dynamic multi-stage aggregation.

    Compatible with FLEX's @aggregate_weights decorator contract.
    Use as: pool.aggregators.map(marfl_aggregate)

    Before calling, ensure:
        1. set_marfl_config(config) has been called
        2. set_marfl_round(i) is called at the start of each round i

    Phase 1 (Ag. Rob): Applies Multi-Krum strict — selects m closest
        clients by geometric distance, aggregates with median.

    Phase 2 (Ag. Combinada): Applies the 3-stage combined pipeline:
        Stage 1: Krum macro pre-filter (exclude most-distant clients)
        Stage 2: Trimmed Mean micro (per-coordinate robust aggregation)
        Stage 3: Cosine momentum inertial weighting (temporal filter)

    Args:
        list_of_weights: Client weight diff vectors (from decorator).

    Returns:
        Aggregated weight vector.
    """
    config = _marfl_state["config"]
    current_round = _marfl_state["current_round"]

    set_tensorly_backend(list_of_weights)

    if config.is_phase1(current_round):
        # Phase 1: Ag. Rob — Multi-Krum strict
        phase_name = "Ag. Rob (Multi-Krum)"
        print(
            f"[MARFL] Round {current_round + 1}/{config.n_rounds} "
            f"| Phase: {phase_name} "
            f"| f={config.phase1_f}, m={config.phase1_m} "
            f"| Clients: {len(list_of_weights)}"
        )
        return _multikrum_strict_f(
            list_of_weights,
            f=config.phase1_f,
            m=config.phase1_m,
        )

    else:
        # Phase 2: Ag. Seq/Combinada — 3-stage pipeline
        phase_name = "Ag. Combinada (Pipeline)"
        print(
            f"[MARFL] Round {current_round + 1}/{config.n_rounds} "
            f"| Phase: {phase_name} "
            f"| Krum-exclude={config.macro_exclude}, "
            f"TrimmedMean={config.micro_trim_proportion}, "
            f"Momentum-beta={config.momentum_beta} "
            f"| Clients: {len(list_of_weights)}"
        )

        final_weights, updated_momentum = combined_pipeline_f(
            list_of_weights,
            config=config,
            momentum_buffer=_marfl_state["momentum_buffer"],
        )

        # Update the momentum buffer in module state
        _marfl_state["momentum_buffer"] = updated_momentum

        return final_weights
