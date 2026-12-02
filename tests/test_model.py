from pathlib import Path

import joblib
import pytest

MODEL_PATH = Path("models/churn_model.pkl")


@pytest.fixture
def model():
    return joblib.load(MODEL_PATH)


def test_model_exists():
    assert MODEL_PATH.exists()


def test_model_loads(model):
    assert model is not None
    assert callable(model.predict)


def test_prediction_probability_contract(model):
    assert callable(model.predict_proba)
    assert len(model.classes_) == 2


def test_model_serialization(model, tmp_path):
    saved = tmp_path / "test_model.pkl"

    joblib.dump(model, saved)
    reloaded = joblib.load(saved)

    assert type(model) is type(reloaded)
