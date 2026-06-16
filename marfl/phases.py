"""
MARFL Phases Module.

Provides preset configurations for common deployment scenarios.
"""
from marfl.config import MARFLConfig


def default_config(n_rounds: int = 50, n_nodes: int = 20) -> MARFLConfig:
    """Default configuration matching the whiteboard diagram (0-50-100).

    Phase 1 (0-50%): Multi-Krum strict with f=1, m=5
    Phase 2 (50-100%): Combined pipeline with Krum filter + TrimmedMean + Momentum
    """
    return MARFLConfig(
        n_rounds=n_rounds,
        n_nodes=n_nodes,
        transition_fraction=0.5,
        phase1_f=1,
        phase1_m=5,
        macro_f=1,
        macro_exclude=2,
        micro_trim_proportion=0.1,
        momentum_beta=0.9,
        momentum_min_alignment=0.0,
    )


def aggressive_config(n_rounds: int = 50, n_nodes: int = 20) -> MARFLConfig:
    """High-security configuration for adversarial environments.

    Late transition (70%) to keep strict filtering longer.
    More aggressive exclusion and trimming.
    Stronger momentum inertia (beta=0.95).
    """
    return MARFLConfig(
        n_rounds=n_rounds,
        n_nodes=n_nodes,
        transition_fraction=0.7,
        phase1_f=2,
        phase1_m=5,
        macro_f=2,
        macro_exclude=4,
        micro_trim_proportion=0.15,
        momentum_beta=0.95,
        momentum_min_alignment=0.1,
    )


def relaxed_config(n_rounds: int = 50, n_nodes: int = 20) -> MARFLConfig:
    """Low-threat configuration prioritizing convergence speed.

    Early transition (30%) to allow more Non-IID diversity sooner.
    Lighter filtering and trimming.
    """
    return MARFLConfig(
        n_rounds=n_rounds,
        n_nodes=n_nodes,
        transition_fraction=0.3,
        phase1_f=1,
        phase1_m=5,
        macro_f=1,
        macro_exclude=1,
        micro_trim_proportion=0.05,
        momentum_beta=0.85,
        momentum_min_alignment=0.0,
    )
