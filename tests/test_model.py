import pytest

from model import CONSTANT, load, split, train


@pytest.fixture(scope="module")
def bundle():
    return train()


def test_data_has_no_target_or_constant_columns():
    X, y, _ = load()
    assert len(X) == 1470 and "Attrition" not in X
    assert not set(CONSTANT) & set(X.columns)
    assert set(y.unique()) == {0, 1} and not X.isna().any().any()


def test_split_is_stratified_and_disjoint():
    X, y, _ = load()
    X_train, X_test, y_train, y_test = split(X, y)
    assert not set(X_train.index) & set(X_test.index)
    assert y_train.mean() == pytest.approx(y_test.mean(), abs=0.01)


def test_metrics_match_the_readme(bundle):
    m = bundle["metrics"]
    assert m["roc_auc"] == pytest.approx(0.786, abs=0.01)
    assert m["report"]["1"]["recall"] == pytest.approx(0.34, abs=0.03)


def test_overtime_raises_the_risk_on_average(bundle):
    X, _, encoders = load()
    risk = {}
    for answer in ("Yes", "No"):
        risk[answer] = bundle["model"].predict_proba(X.assign(OverTime=encoders["OverTime"].transform([answer])[0]))[:, 1].mean()
    assert risk["Yes"] > risk["No"]
