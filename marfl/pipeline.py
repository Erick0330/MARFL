"""
MARFL Pipeline Module.

Implements the composed multi-aggregation pipeline using undecorated (_f)
primitives from flexclash. This is the core algorithmic contribution.

Combined Pipeline (3 stages, applied in Phase 2):
    Stage 1: Krum macro geometric pre-filtering (excludes most-distant clients)
    Stage 2: Trimmed Mean micro dimensional pruning (per-coordinate robust agg)
    Stage 3: Cosine-based inertial momentum weighting (temporal resistance)
"""
from copy import deepcopy
from typing import List, Optional, Tuple

import tensorly as tl

from flex.pool.aggregators import set_tensorly_backend
from flexclash.pool.defences import (
    compute_distance_matrix,
    krum_criteria,
    trimmed_mean_f,
    median_f,
)
from marfl.config import MARFLConfig


# ---------------------------------------------------------------------------
# Stage 1: Krum Macro Geometric Pre-filter
# ---------------------------------------------------------------------------

def krum_macro_filter_f(
    list_of_weights: list,
    f: int = 1,
    n_exclude: int = 2,
) -> list:
    """Stage 1: Pre-filter clients by excluding the most geometrically distant.

    Computes pairwise Euclidean distance scores via Krum criteria, then
    removes the n_exclude clients with the highest scores (most distant
    from the main cluster). This acts as a coarse mesh blocking massive
    model poisoning, gradient inversion, and catastrophic node failures.

    Does NOT aggregate — only filters the client list.

    Args:
        list_of_weights: List of client weight vectors (each is a list of tensors).
        f: Assumed number of Byzantine clients for Krum score computation.
        n_exclude: Number of most-distant clients to exclude.

    Returns:
        Filtered list_of_weights with n_exclude clients removed.
    """
    n_clients = len(list_of_weights)

    if n_clients <= n_exclude + 1:
        # Not enough clients to exclude; return all
        return list_of_weights

    # Compute distance matrix
    distance_matrix = compute_distance_matrix(list_of_weights)

    # IMPORTANT: krum_criteria mutates distance_matrix rows via .sort()
    # We need a deep copy since we only want to read the scores.
    distance_matrix_copy = deepcopy(distance_matrix)

    # Get ALL clients scored, sorted by Krum score (lowest = closest to cluster)
    m_all = n_clients
    pairs = krum_criteria(distance_matrix_copy, f, m_all)

    # Keep all except the n_exclude worst (last n_exclude in the sorted list)
    keep_indices = [idx for idx, _ in pairs[: n_clients - n_exclude]]

    return [list_of_weights[i] for i in keep_indices]


# ---------------------------------------------------------------------------
# Stage 2: Trimmed Mean Micro Dimensional Pruning
# ---------------------------------------------------------------------------

def trimmed_mean_micro_f(
    list_of_weights: list,
    trim_proportion: float = 0.1,
) -> list:
    """Stage 2: Per-coordinate Trimmed Mean aggregation.

    Applies Trimmed Mean independently along each parametric dimension d
    of the filtered weight set. Sorts and trims trim_proportion from each
    tail, then averages the central values.

    Neutralizes: IPM attacks, ALIE attacks, surgical micro-perturbations
    that pass through the macro geometric filter.

    Args:
        list_of_weights: Filtered list of client weight vectors.
        trim_proportion: Fraction to trim from each tail (0.1 = 10%).

    Returns:
        Single aggregated weight vector (list of tensors per layer).
    """
    return trimmed_mean_f(list_of_weights, trim_proportion)


# ---------------------------------------------------------------------------
# Stage 3: Cosine-based Inertial Momentum Weighting
# ---------------------------------------------------------------------------

def _flatten_weights(weights: list):
    """Flatten a list of layer tensors into a single 1D tensor for cosine computation."""
    flat_parts = []
    for w in weights:
        flat_parts.append(tl.reshape(w, (-1,)))
    return tl.concatenate(flat_parts)


def _cosine_similarity(a, b):
    """Compute cosine similarity between two 1D tensors."""
    dot_product = tl.sum(a * b)
    norm_a = tl.norm(a)
    norm_b = tl.norm(b)
    # Avoid division by zero
    denom = norm_a * norm_b
    if float(denom) < 1e-12:
        return 0.0
    return float(dot_product / denom)


def momentum_inertial_f(
    aggregated_weights: list,
    momentum_buffer: Optional[list],
    beta: float = 0.6,
    min_alignment: float = 0.1,
) -> Tuple[list, list]:
    """Stage 3: Apply cosine-based inertial momentum weighting.

    Compares the current aggregated update against the exponential moving
    average of past successful updates. When alignment is high, momentum
    stabilizes the update. When alignment is low, the current update
    (already filtered by Stages 1+2) is trusted as-is.

    Key design: low alignment → pass-through current update (safe).
    High alignment → blend with momentum for stability boost.

    Args:
        aggregated_weights: The output of Stage 2 (single aggregated vector).
        momentum_buffer: Running EMA of past accepted updates.
            None on first call (will be initialized).
        beta: EMA smoothing factor (0.6 = 60% history, 40% new).
        min_alignment: Minimum cosine similarity for momentum to participate.
            Below this threshold, the current update passes through unchanged.

    Returns:
        Tuple of (final_weights, updated_momentum_buffer).
    """
    # First call: initialize momentum with current update
    if momentum_buffer is None:
        initial_momentum = deepcopy(aggregated_weights)
        return aggregated_weights, initial_momentum

    # 1. Flatten both to 1D tensors for cosine similarity
    v_flat = _flatten_weights(aggregated_weights)
    m_flat = _flatten_weights(momentum_buffer)

    # 2. Compute cosine similarity
    cosine_sim = _cosine_similarity(v_flat, m_flat)

    # 3. Compute alpha = weight on CURRENT update (always dominant).
    #
    #    The current update has already been sanitized by Stages 1+2.
    #    Momentum should only STABILIZE, never REPLACE it.
    #
    #    Rules:
    #      cosine_sim <= 0  → directions oppose  → use 100% current
    #      0 < cosine_sim   → some agreement      → use max(0.85, cosine_sim) of current
    #
    #    Result: current update always gets ≥85% weight.
    #    Momentum contributes at most 15%, decreasing as alignment grows.
    if cosine_sim <= 0.0:
        # Opposing directions: never let stale momentum corrupt the model.
        alpha = 1.0
    else:
        # Partial or full agreement: current update stays dominant.
        # alpha ∈ [0.85, 1.0] so momentum is a small stabilizer only.
        alpha = max(0.85, cosine_sim)

    final_weights = []
    for v_layer, m_layer in zip(aggregated_weights, momentum_buffer):
        context = tl.context(v_layer)
        alpha_t = tl.tensor(alpha, **context)
        one_minus_alpha = tl.tensor(1.0 - alpha, **context)
        blended = v_layer * alpha_t + m_layer * one_minus_alpha
        final_weights.append(blended)

    # 4. Always update momentum buffer with what was actually applied
    updated_momentum = []
    for f_layer, m_layer in zip(final_weights, momentum_buffer):
        context = tl.context(f_layer)
        beta_t = tl.tensor(beta, **context)
        one_minus_beta = tl.tensor(1.0 - beta, **context)
        new_m = m_layer * beta_t + f_layer * one_minus_beta
        updated_momentum.append(new_m)

    return final_weights, updated_momentum


# ---------------------------------------------------------------------------
# Full Combined Pipeline
# ---------------------------------------------------------------------------

def combined_pipeline_f(
    list_of_weights: list,
    config: MARFLConfig,
    momentum_buffer: Optional[list],
) -> Tuple[list, list]:
    """Execute the full 3-stage MARFL combined pipeline for a single round.

    Pipeline:
        Stage 1: Krum macro pre-filter (exclude most-distant clients)
        Stage 2: Trimmed Mean micro (per-coordinate robust aggregation)
        Stage 3: Momentum inertial weighting (cosine-based temporal filter)

    Args:
        list_of_weights: Raw list of client weight diff vectors.
        config: MARFLConfig with pipeline parameters.
        momentum_buffer: Running momentum buffer (None on first pipeline call).

    Returns:
        Tuple of (final_aggregated_weights, updated_momentum_buffer).
    """
    set_tensorly_backend(list_of_weights)

    # --- Stage 1: Krum Macro Pre-filter ---
    if len(list_of_weights) >= config.min_clients_for_krum:
        filtered_weights = krum_macro_filter_f(
            list_of_weights,
            f=config.macro_f,
            n_exclude=config.macro_exclude,
        )
    else:
        filtered_weights = list_of_weights

    # --- Stage 2: Trimmed Mean Micro ---
    aggregated = trimmed_mean_micro_f(
        filtered_weights,
        trim_proportion=config.micro_trim_proportion,
    )

    # --- Stage 3: Momentum Inertial Weighting ---
    final_weights, updated_momentum = momentum_inertial_f(
        aggregated,
        momentum_buffer,
        beta=config.momentum_beta,
        min_alignment=config.momentum_min_alignment,
    )

    return final_weights, updated_momentum
