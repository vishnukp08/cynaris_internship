from w3d5_tuning import load_and_split_wine, tune_svm_and_knn


def test_tuned_models_beat_chance():
    X_train, X_test, y_train, y_test = load_and_split_wine()
    grid_search, random_search = tune_svm_and_knn(X_train, y_train)

    assert grid_search.best_score_ > 0.80
    assert random_search.best_score_ > 0.80
    assert len(grid_search.predict(X_test)) == len(y_test)
    assert len(random_search.predict(X_test)) == len(y_test)
