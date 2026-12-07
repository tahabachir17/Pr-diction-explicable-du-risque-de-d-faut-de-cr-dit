from credit_xai import config


def test_dataset_shape_and_target(dataset):
    X, y = dataset["X"], dataset["y"]
    assert X.shape == (1000, 20)
    assert list(X.columns) == config.MODEL_FEATURES
    assert set(y.unique()) == {0, 1}
    assert abs(y.mean() - 0.30) < 1e-9  # 300 mauvais payeurs sur 1000


def test_split_is_stratified(dataset):
    assert len(dataset["X_test"]) == 200
    assert abs(dataset["y_train"].mean() - dataset["y_test"].mean()) < 0.01


def test_no_missing_values(dataset):
    assert not dataset["X"].isna().any().any()
