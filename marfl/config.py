"""
MARFL Configuration Module.

Defines the configuration for the Multi-Aggregation Robust Federated Learning
algorithm (Agregacion Dinamica y Multietapa).

Two temporal phases:
    - Phase 1 (0% - transition): "Ag. Rob" — Multi-Krum strict
    - Phase 2 (transition - 100%): "Ag. Seq/Combinada" — 3-stage combined pipeline

Three intra-round stages (applied in Phase 2):
    - Stage 1: Krum macro geometric pre-filtering
    - Stage 2: Trimmed Mean micro dimensional pruning
    - Stage 3: Cosine-based inertial momentum weighting
"""
from dataclasses import dataclass


@dataclass
class MARFLConfig:
    """Complete configuration for the MARFL algorithm.

    Attributes:
        n_rounds: Total number of federated training rounds.
        n_nodes: Total number of clients in the federation.
        transition_fraction: Fraction of training at which to switch from
            Ag. Rob to Ag. Combinada. Default 0.5 (50%) as per the whiteboard diagram.

        phase1_f: Assumed number of Byzantine clients for Multi-Krum in Phase 1.
        phase1_m: Number of clients to select in Multi-Krum for Phase 1.

        macro_f: Assumed Byzantine clients for Krum macro filter in Stage 1.
        macro_exclude: Number of most-distant clients to exclude in Stage 1.
        micro_trim_proportion: Fraction to trim from each tail in Stage 2.

        momentum_beta: Exponential moving average smoothing factor for momentum.
        momentum_min_alignment: Minimum cosine similarity threshold to accept
            an update. Updates with lower alignment are attenuated.

        min_clients_for_krum: Minimum number of clients required for Krum-based
            selection. Falls back to direct aggregation if fewer clients.
    """

    n_rounds: int = 50
    n_nodes: int = 20
    transition_fraction: float = 0.5

    # Phase 1 (0% - 50%): Ag. Rob — Multi-Krum strict
    phase1_f: int = 1
    phase1_m: int = 5

    # Phase 2 (50% - 100%): Combined Pipeline
    # Stage 1: Krum macro pre-filter
    macro_f: int = 1
    macro_exclude: int = 2
    # Stage 2: Trimmed Mean micro
    micro_trim_proportion: float = 0.1
    # Stage 3: Inertial momentum
    momentum_beta: float = 0.6
    momentum_min_alignment: float = 0.1

    min_clients_for_krum: int = 4

    @property
    def transition_round(self) -> int:
        """The round number at which the phase transition occurs."""
        return int(self.transition_fraction * self.n_rounds)

    def is_phase1(self, current_round: int) -> bool:
        """Check if current round is in Phase 1 (Ag. Rob)."""
        return current_round < self.transition_round

    def is_phase2(self, current_round: int) -> bool:
        """Check if current round is in Phase 2 (Ag. Combinada)."""
        return current_round >= self.transition_round
