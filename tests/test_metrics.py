import numpy as np
import pytest
from scipy.special import softmax
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from lesionlab.config import CLASSES, MEL
from lesionlab.evaluate.bootstrap import bootstrap
from lesionlab.evaluate.calibration import (
    brier,
    calibrated_prob,
    ece,
    fit_temperature,
    nll,
    unweight,
)
from lesionlab.evaluate.metrics import (
    balanced_accuracy,
    confusion,
    cutoff_at_specificity,
    per_class_table,
    recall_specificity,
    to_lesions,
)

N = len(CLASSES)


@pytest.fixture(scope="module")
def scored():
    rng = np.random.default_rng(3)
    y = rng.choice(N, 3000, p=[0.03, 0.05, 0.1, 0.02, 0.1, 0.68, 0.02])
    logits = rng.normal(size=(3000, N)) + 1.5 * np.eye(N)[y]
    return y, logits


def test_lesion_average_by_hand():
    prob = np.zeros((3, N))
    prob[0, 0], prob[1, 1], prob[2, 2] = 1, 1, 1
    out = to_lesions(np.array(["b", "b", "a"]), np.array([4, 4, 5]), prob)
    assert out.lesion_id.tolist() == ["a", "b"]
    assert out.y.tolist() == [5, 4]
    assert out.prob[1, :2].tolist() == [0.5, 0.5]


def test_lesion_with_two_labels_is_rejected():
    with pytest.raises(ValueError, match="different labels"):
        to_lesions(np.array(["a", "a"]), np.array([1, 2]), np.full((2, N), 1 / N))


def test_cutoff_by_hand():
    negatives = np.arange(1, 11) / 10  # 0.1 ... 1.0
    score = np.append(negatives, [0.95, 0.85])
    positive = np.array([False] * 10 + [True] * 2)
    cut = cutoff_at_specificity(score, positive, 0.9)
    assert cut == pytest.approx(0.9)
    recall, specificity = recall_specificity(score > cut, positive)
    assert (recall, specificity) == (0.5, 0.9)


@pytest.mark.parametrize("target", [0.5, 0.8, 0.9, 0.95, 1.0])
def test_cutoff_reaches_the_target_even_with_ties(target):
    rng = np.random.default_rng(0)
    score = rng.integers(0, 12, 500) / 12
    positive = rng.random(500) < 0.2
    cut = cutoff_at_specificity(score, positive, target)
    assert recall_specificity(score > cut, positive)[1] >= target


def test_per_class_table_matches_sklearn(scored):
    y, logits = scored
    prob = softmax(logits, axis=1)
    pred = prob.argmax(1)
    precision, recall, f1, support = precision_recall_fscore_support(y, pred, labels=range(N))
    table = per_class_table(y, prob)
    np.testing.assert_allclose(table["recall"], recall)
    np.testing.assert_allclose(table["precision"], precision)
    np.testing.assert_allclose(table["f1"], f1)
    assert table["lesions"].tolist() == support.tolist()
    assert balanced_accuracy(y, pred) == pytest.approx(balanced_accuracy_score(y, pred))
    np.testing.assert_array_equal(confusion(y, pred), confusion_matrix(y, pred, labels=range(N)))


def test_always_saying_nevus_looks_accurate_but_finds_no_melanoma(scored):
    """Why accuracy is not the headline metric."""
    y, _ = scored
    prob = np.tile(np.eye(N)[CLASSES.index("nv")], (len(y), 1))
    assert (prob.argmax(1) == y).mean() > 0.65
    assert per_class_table(y, prob).loc[MEL, "recall"] == 0
    assert balanced_accuracy(y, prob.argmax(1)) == pytest.approx(1 / N)


def test_unweighting_recovers_the_true_probabilities():
    """A model trained with weights w learns p*w; subtracting log(w) must give p back."""
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(N), 200)
    w = np.array([5.0, 3, 1.5, 9, 1.4, 0.2, 8])
    learned = np.log(p * w / (p * w).sum(1, keepdims=True))
    np.testing.assert_allclose(softmax(unweight(learned, w), axis=1), p)


def test_temperature_recovers_known_overconfidence():
    rng = np.random.default_rng(0)
    true_logits = rng.normal(scale=2, size=(20000, N))
    p = softmax(true_logits, axis=1)
    y = (p.cumsum(1) > rng.random((20000, 1))).argmax(1)
    overconfident = true_logits * 2.5
    t = fit_temperature(overconfident, y)
    assert t == pytest.approx(2.5, rel=0.05)
    assert nll(overconfident / t, y) < nll(overconfident, y)
    fixed = calibrated_prob(overconfident, np.ones(N), t)
    raw = softmax(overconfident, axis=1)
    assert ece(fixed[:, MEL], y == MEL) < ece(raw[:, MEL], y == MEL)
    assert brier(fixed, y) < brier(raw, y)


def test_temperature_never_changes_the_predicted_class(scored):
    _, logits = scored
    a = calibrated_prob(logits, np.ones(N), 0.5).argmax(1)
    b = calibrated_prob(logits, np.ones(N), 4.0).argmax(1)
    np.testing.assert_array_equal(a, b)


def test_bootstrap_matches_the_normal_approximation():
    hits = np.array([1] * 70 + [0] * 30)
    ci = bootstrap(lambda i: hits[i].mean(), np.zeros(100), n_resamples=4000)
    half = 1.96 * np.sqrt(0.7 * 0.3 / 100)
    assert ci.estimate == pytest.approx(0.7)
    assert ci.low == pytest.approx(0.7 - half, abs=0.02)
    assert ci.high == pytest.approx(0.7 + half, abs=0.02)


def test_paired_comparison():
    rng = np.random.default_rng(1)
    a = rng.random(400) < 0.70
    strata = np.zeros(400)
    same = bootstrap(lambda i: a[i].mean() - a[i].mean(), strata, 500)
    assert (same.low, same.high) == (0, 0)
    assert not same.excludes_zero()
    better = a | (rng.random(400) < 0.5)
    assert bootstrap(lambda i: better[i].mean() - a[i].mean(), strata, 500).excludes_zero()
