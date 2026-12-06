"""How big a drift score gets by luck alone: the formula, the random-row null and the block null."""
import numpy as np

from drift.metrics.psi import score_from_counts


def luck_formula(c, bins, n, n_ref, form="psi"):
    """Noise floor for a window of n rows vs a reference of n_ref rows.

    PSI grows like (bins - 1) * (1/n_ref + 1/n); JS is a distance (a square root), so it grows
    like the square root of that. c = q99 / mean of the random-row null (about 2 for PSI).
    """
    noise = (bins - 1) * (1 / n_ref + 1 / n)
    if form == "js":
        noise = np.sqrt(noise)
    return c * noise


def random_row_null(ref_ids, full_counts, n, kind, n_draws=200, seed=42):
    """Scores of n random reference rows vs the rest of the reference: pure luck at window size n.

    ref_ids: each reference row's bucket number (profiles.bucket_ids), computed once.
    """
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n_draws):
        idx = rng.choice(len(ref_ids), size=n, replace=False)
        sample = np.bincount(ref_ids[idx], minlength=len(full_counts))   # counts of the fake window
        rest = full_counts - sample                                      # the rest, without re-binning
        scores.append(score_from_counts(rest, sample, kind))
    return np.array(scores)


def block_null(ref_ids, full_counts, mask, kind):
    """Score of one real block of the reference (e.g. one month) vs the rest of the reference."""
    block = np.bincount(ref_ids[mask], minlength=len(full_counts))
    rest = full_counts - block
    return score_from_counts(rest, block, kind)
