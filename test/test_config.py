"""python -m pytest test/test_config.py"""
import pytest

from config.config import args_custom, args_data, args_model, args_train
from src.schema.config import AugmentPreset, CustomConfig, DataConfig, EarlyStopping, ModelConfig, TrainConfig
from src.utils.clearml import ignored_values


@pytest.mark.parametrize("schema, values", [
    (TrainConfig, args_train), (EarlyStopping, args_train["early_stopping"]), (ModelConfig, args_model),
    (AugmentPreset, args_data["augment_preset_train"]), (DataConfig, args_data), (CustomConfig, args_custom),
])
def test_decimal_settings_have_a_decimal_default(schema, values):
    """ClearML would turn down 0.05 for a default of 0."""
    wrong = [n for n, f in schema.__fields__.items() if f.type_ is float and isinstance(values.get(n), int)]
    assert not wrong


def test_values_the_run_does_not_use_are_found():
    groups = {"3_Training": {"weight_decay": 0, "lr": 0.001, "epoch": 5, "early_stopping": {"patience": 3}, "tuner": {"batch_size": True}}}
    asked = {"3_Training/weight_decay": "0.05", "3_Training/lr": "1e-3", "3_Training/epoch": "5", "3_Training/early_stopping/patience": "3", "3_Training/tuner/batch_size": "True"}
    assert ignored_values(asked, groups) == {"3_Training/weight_decay": ("0.05", 0)}
