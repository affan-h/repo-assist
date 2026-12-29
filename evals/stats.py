"""Uncertainty for small evaluation sets: bootstrap intervals and paired significance tests.

With a few dozen questions, a 10-point difference between two systems can be noise.
Every headline number is reported with a 95% bootstrap interval over questions, and
pairs of systems are compared on the *same* questions (paired tests), which is far
more sensitive than comparing two independent averages.
"""

import math

import numpy as np

N_BOOTSTRAP = 5000
SEED = 7


def bootstrap_ci(values: list[float], alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean."""
    data = np.asarray(values, dtype=float)
    if len(data) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(SEED)
    means = rng.choice(data, size=(N_BOOTSTRAP, len(data)), replace=True).mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_diff(a: list[float], b: list[float], alpha: float = 0.05) -> tuple[float, float, float]:
    """Mean of (a - b) over paired questions, with a bootstrap interval."""
    diffs = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    low, high = bootstrap_ci(list(diffs), alpha)
    return float(diffs.mean()), low, high


def sign_flip_test(a: list[float], b: list[float], n: int = 20_000) -> float:
    """Two-sided p-value for the mean paired difference, on the same scores as the interval.

    If the systems were equivalent, each question's difference could as well have had the
    opposite sign. Unlike McNemar's test this keeps partial credit, so it answers the same
    question as `paired_bootstrap_diff`.
    """
    diffs = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    diffs = diffs[diffs != 0]
    if len(diffs) == 0:
        return 1.0
    signs = np.random.default_rng(SEED).choice([-1.0, 1.0], size=(n, len(diffs)))
    extreme = np.abs((signs * diffs).sum(axis=1)) >= abs(diffs.sum()) - 1e-9
    return float((extreme.sum() + 1) / (n + 1))


def cluster_bootstrap_diff(a: list[float], b: list[float], clusters: list[str],
                           alpha: float = 0.05) -> tuple[float, float]:
    """Interval for the mean difference when questions sharing a source aren't independent.

    Whole clusters are resampled, so seven questions about one document count as one draw.
    """
    groups: dict[str, list[float]] = {}
    for x, y, cluster in zip(a, b, clusters, strict=True):
        groups.setdefault(cluster, []).append(x - y)
    sums = np.array([sum(g) for g in groups.values()])
    sizes = np.array([len(g) for g in groups.values()])
    picks = np.random.default_rng(SEED).integers(0, len(sums), size=(N_BOOTSTRAP, len(sums)))
    means = sums[picks].sum(axis=1) / sizes[picks].sum(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def mcnemar_exact(a_correct: list[bool], b_correct: list[bool]) -> dict:
    """Exact McNemar test on paired binary outcomes.

    Only discordant questions matter: `a_only` that A got right and B wrong, and
    vice versa. Under the null hypothesis each discordant pair is a fair coin flip.
    """
    a_only = sum(1 for x, y in zip(a_correct, b_correct, strict=True) if x and not y)
    b_only = sum(1 for x, y in zip(a_correct, b_correct, strict=True) if y and not x)
    n = a_only + b_only
    if n == 0:
        return {"a_only": 0, "b_only": 0, "p_value": 1.0}
    tail = sum(math.comb(n, k) for k in range(min(a_only, b_only) + 1)) / 2 ** n
    return {"a_only": a_only, "b_only": b_only, "p_value": min(1.0, 2 * tail)}


def cohens_kappa(a: list[bool], b: list[bool]) -> float:
    """Agreement between two raters beyond what chance would produce (1 = perfect, 0 = chance)."""
    n = len(a)
    if n == 0:
        return float("nan")
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)
