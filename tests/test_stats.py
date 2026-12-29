import pytest

from evals.stats import bootstrap_ci, mcnemar_exact, paired_bootstrap_diff


def test_bootstrap_interval_contains_the_mean_and_narrows_with_n():
    low, high = bootstrap_ci([1, 0] * 10)
    assert low < 0.5 < high
    wide = high - low
    low, high = bootstrap_ci([1, 0] * 200)
    assert (high - low) < wide / 3


def test_paired_difference():
    mean, low, high = paired_bootstrap_diff([1, 1, 1, 1, 0] * 8, [0, 1, 0, 1, 0] * 8)
    assert mean == pytest.approx(0.4) and low > 0


def test_mcnemar_exact_matches_binomial():
    # 10 discordant pairs, 9 favour A: two-sided p = 2 * P(X <= 1 | n=10, p=.5) = 22/1024
    a = [True] * 9 + [False] + [True] * 5
    b = [False] * 9 + [True] + [True] * 5
    result = mcnemar_exact(a, b)
    assert (result["a_only"], result["b_only"]) == (9, 1)
    assert result["p_value"] == pytest.approx(22 / 1024)
    assert mcnemar_exact([True, False], [True, False])["p_value"] == 1.0


def test_cohens_kappa():
    from evals.stats import cohens_kappa
    assert cohens_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    # agreement no better than chance
    assert cohens_kappa([True, True, False, False], [True, False, True, False]) == pytest.approx(0.0)


def test_sign_flip_uses_partial_credit():
    from evals.stats import sign_flip_test
    assert sign_flip_test([1, 1, 1], [1, 1, 1]) == 1.0
    assert sign_flip_test([1.0] * 12, [0.5] * 12) < 0.01      # McNemar would call these all "solved": no difference
    assert sign_flip_test([1, 0, 1, 0], [0, 1, 0, 1]) > 0.5


def test_related_questions_widen_the_interval():
    from evals.stats import cluster_bootstrap_diff, paired_bootstrap_diff
    a, b = [1] * 6 + [0, 1, 0, 1], [0] * 6 + [1, 0, 1, 0]
    _, low, high = paired_bootstrap_diff(a, b)
    clustered = cluster_bootstrap_diff(a, b, ["notes"] * 6 + ["w", "x", "y", "z"])
    independent = cluster_bootstrap_diff(a, b, [str(i) for i in range(10)])
    assert clustered[1] - clustered[0] > high - low
    assert abs(independent[0] - low) < 0.15
