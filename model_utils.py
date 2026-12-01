# Standard libraries
from time import perf_counter

# Third-party libraries
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor


# ============================================================
# INFERENCE PERFORMANCE
# ============================================================

def measure_inference_time(model, X, n_samples=1000):
    """
    Measure the average inference time per individual prediction.

    Parameters
    ----------
    model : object
        Trained regression model.

    X : pd.DataFrame or np.ndarray
        Input features with the appropriate preprocessing.

    n_samples : int
        Maximum number of individual predictions to evaluate.

    Returns
    -------
    float
        Average inference time per prediction in seconds.
    """

    n_samples = min(n_samples, len(X))

    samples = [
        X.iloc[[i]] if isinstance(X, pd.DataFrame)
        else X[i:i + 1]
        for i in range(n_samples)
    ]

    # Warm-up
    model.predict(samples[0])

    # Measure individual prediction times
    start_time = perf_counter()

    for sample in samples:
        model.predict(sample)

    total_time = perf_counter() - start_time

    return total_time / n_samples


# ============================================================
# 1. EVALUATION METRICS
# ============================================================

def calculate_metrics(y_actual, y_pred):
    """
    Calculate regression and prediction-specific metrics
    for remaining-stall prediction.

    Parameters
    ----------
    y_actual : array-like
        Actual optimal remaining stalls.

    y_pred : array-like
        Predicted remaining stalls.

    Returns
    -------
    dict
        Regression errors, overestimation and underestimation
        rates, and positive stall detection rate.
    """

    y_actual = np.asarray(y_actual)
    y_pred = np.asarray(y_pred)

    # Identify positive and zero target samples
    positive_mask = y_actual > 0
    zero_mask = y_actual == 0

    return {
        "MAE": mean_absolute_error(y_actual, y_pred),

        "RMSE": np.sqrt(mean_squared_error(y_actual, y_pred)),

        "MAE_positive": mean_absolute_error(
            y_actual[positive_mask], y_pred[positive_mask]
        ),

        "MAE_zero": mean_absolute_error(
            y_actual[zero_mask], y_pred[zero_mask]
        ),

        "overestimation_rate": (
                (y_pred > y_actual + 1e-8).mean() * 100
        ),

        "underestimation_rate": (
                (y_pred < y_actual - 1e-8).mean() * 100
        ),

        "positive_detection_rate": (
                (y_pred[positive_mask] >= 0.5).mean() * 100
        )
    }


# ============================================================
# BASELINE PREDICTORS
# ============================================================

def predict_zero(X):
    """Predict zero remaining stalls for every state."""

    return np.zeros(len(X))


def predict_forced_stall(X):
    """Predict remaining stalls based on immediate forced stalls."""

    return X["forced_stall"].to_numpy()


# ============================================================
# LINEAR REGRESSION
# ============================================================

def train_linear_regression(X_train_scaled, y_train, verbose=True):
    """
    Train a Linear Regression model using standardized features.

    Returns
    -------
    model : LinearRegression
        Trained regression model.

    training_time : float
        Model training time in seconds.
    """

    model = LinearRegression()

    # Train model
    start_time = perf_counter()

    model.fit(X_train_scaled, y_train)

    training_time = perf_counter() - start_time

    if verbose:
        print(f"Linear Regression training time: {training_time:.6f} seconds")

    return model, training_time


# ============================================================
# DECISION TREE REGRESSOR
# ============================================================

def train_decision_tree(X_train, y_train, verbose=True):
    """
    Train a Decision Tree Regressor using the selected
    experimental hyperparameters.

    Returns
    -------
    model : DecisionTreeRegressor
        Trained regression model.

    training_time : float
        Model training time in seconds.
    """

    model = DecisionTreeRegressor(
        max_depth=10,
        min_samples_leaf=5,
        random_state=42
    )

    # Train model
    start_time = perf_counter()

    model.fit(X_train, y_train)

    training_time = perf_counter() - start_time

    if verbose:
        print(f"Decision Tree training time: {training_time:.6f} seconds")

    return model, training_time


# ============================================================
# RANDOM FOREST REGRESSOR
# ============================================================

def train_random_forest(X_train, y_train, verbose=True):
    """
    Train a Random Forest Regressor using the selected
    experimental hyperparameters.

    Returns
    -------
    model : RandomForestRegressor
        Trained regression model.

    training_time : float
        Model training time in seconds.
    """

    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    )

    # Train model
    start_time = perf_counter()

    model.fit(X_train, y_train)

    training_time = perf_counter() - start_time

    if verbose:
        print(f"Random Forest training time: {training_time:.6f} seconds")

    return model, training_time


# ============================================================
# MULTILAYER PERCEPTRON REGRESSOR
# ============================================================

def train_mlp(X_train_scaled, y_train, verbose=True):
    """
    Train a Multilayer Perceptron Regressor using the selected
    experimental hyperparameters and standardized features.

    Returns
    -------
    model : MLPRegressor
        Trained regression model.

    training_time : float
        Model training time in seconds.
    """

    model = MLPRegressor(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        solver="adam",
        learning_rate_init=0.001,
        batch_size=256,
        max_iter=200,
        random_state=42
    )

    # Train model
    start_time = perf_counter()

    model.fit(X_train_scaled, y_train)

    training_time = perf_counter() - start_time

    if verbose:
        print(f"MLP training time: {training_time:.6f} seconds")

    return model, training_time


# ============================================================
# 1. EVALUATION METRICS
# ============================================================

def calculate_metrics(y_actual, y_pred):
    """
    Calculate regression and prediction-specific metrics
    for remaining-stall prediction.

    Parameters
    ----------
    y_actual : array-like
        Actual optimal remaining stalls.

    y_pred : array-like
        Predicted remaining stalls.

    Returns
    -------
    dict
        Regression errors, overestimation and underestimation
        rates, and positive stall detection rate.
    """

    y_actual = np.asarray(y_actual)
    y_pred = np.asarray(y_pred)

    # Identify positive and zero target samples
    positive_mask = y_actual > 0
    zero_mask = y_actual == 0

    return {
        "MAE": mean_absolute_error(y_actual, y_pred),

        "RMSE": np.sqrt(mean_squared_error(y_actual, y_pred)),

        "MAE_positive": mean_absolute_error(
            y_actual[positive_mask], y_pred[positive_mask]
        ),

        "MAE_zero": mean_absolute_error(
            y_actual[zero_mask], y_pred[zero_mask]
        ),

        "overestimation_rate": (
                (y_pred > y_actual + 1e-8).mean() * 100
        ),

        "underestimation_rate": (
                (y_pred < y_actual - 1e-8).mean() * 100
        ),

        "positive_detection_rate": (
                (y_pred[positive_mask] >= 0.5).mean() * 100
        )
    }
