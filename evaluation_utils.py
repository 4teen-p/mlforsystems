# Standard libraries
from time import perf_counter

# Third-party libraries
import numpy as np

# Local modules
from riscv_scheduler import RiscvScheduler
from ml_scheduler import MLHeuristicScheduler
from dataset_utils import FEATURE_COLUMNS

import pandas as pd

from pathlib import Path
from tqdm.auto import tqdm

import platform
import pickle
import psutil
import tracemalloc

from sklearn.base import clone

from sklearn.metrics import mean_absolute_error


def get_hardware_specs():
    hardware = {
        "Operating System": platform.platform(),
        "Processor": platform.processor(),
        "Physical CPU Cores": psutil.cpu_count(logical=False),
        "Logical CPU Cores": psutil.cpu_count(logical=True),
        "Total RAM (GB)": (
                psutil.virtual_memory().total / (1024 ** 3)
        )
    }

    return pd.DataFrame(hardware.items(), columns=["Item", "Value"])


# ============================================================
# 1. INDIVIDUAL SCHEDULER EVALUATION
# ============================================================

def evaluate_scheduler(instructions, model_name="Manual A*", model=None, model_scaler=None,
                       max_expansions=100000):
    # Initialize scheduler
    if model is None:
        scheduler = RiscvScheduler(instructions)

    else:
        scheduler = MLHeuristicScheduler(instructions, model, FEATURE_COLUMNS, model_scaler)

    # Evaluate original instruction schedule
    original_schedule = list(range(len(scheduler.instrs)))

    original_stalls = scheduler.count_stalls(original_schedule)
    original_cycles = scheduler.schedule_cost(original_schedule)

    # Execute selected search method
    start_time = perf_counter()

    if model_name == "UCS":
        schedule, cost, expanded, status = scheduler.ucs(max_expansions=max_expansions)

    elif model_name == "Forced-Stall A*":
        schedule, cost, expanded, status = scheduler.astar_search(max_expansions=max_expansions, use_forced_stall=True)

    else:
        schedule, cost, expanded, status = scheduler.astar_search(max_expansions=max_expansions)

    execution_time = perf_counter() - start_time

    # Initialize evaluation results
    result = {
        "model": model_name,
        "instruction_count": len(instructions),
        "original_stalls": original_stalls,
        "original_cycles": original_cycles,
        "schedule": schedule,
        "scheduled_stalls": np.nan,
        "scheduled_cycles": np.nan,
        "expanded_states": expanded,
        "execution_time": execution_time,
        "heuristic_calls": getattr(scheduler, "heuristic_calls", np.nan),
        "speedup": np.nan,
        "status": status
    }

    # Evaluate successfully completed schedules
    if status == "goal":

        # Verify instruction completeness
        assert sorted(schedule) == original_schedule

        # Verify dependency ordering
        positions = {idx: pos for pos, idx in enumerate(schedule)}

        for predecessor, successors in scheduler.dag.items():
            for successor in successors:
                assert positions[predecessor] < positions[successor]

        # Calculate optimized schedule performance
        scheduled_stalls = scheduler.count_stalls(schedule)

        scheduled_cycles = scheduler.schedule_cost(schedule)

        # Verify consistency with search cost
        assert np.isclose(cost, scheduled_cycles)

        result.update({
            "scheduled_stalls": scheduled_stalls,
            "scheduled_cycles": scheduled_cycles,
            "speedup": original_cycles / scheduled_cycles
        })

    return result


# ============================================================
# 2. BENCHMARK DATASET EVALUATION
# ============================================================

def evaluate_benchmark(df_benchmark, selected_models, max_expansions=100000,
                       output_path="datasets/scheduler_benchmark_results.csv", verbose=True):
    benchmark_results = []

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

    start_time = perf_counter()

    for entry in tqdm(
            df_benchmark.to_dict("records"),
            desc="Evaluating benchmark blocks",
            disable=not verbose
    ):

        for name, (model, model_scaler) in selected_models.items():
            result = evaluate_scheduler(
                instructions=entry["instructions"],
                model_name=name,
                model=model,
                model_scaler=model_scaler,
                max_expansions=max_expansions
            )

            # Include benchmark reference information
            result["block_id"] = entry["block_id"]
            result["optimal_stalls"] = entry["optimal_stalls"]
            result["optimal_cycles"] = entry["optimal_cycles"]

            benchmark_results.append(result)

        # Save incremental results after each basic block
        if output_path is not None:
            pd.DataFrame(benchmark_results).to_csv(
                output_path,
                index=False
            )

    total_time = perf_counter() - start_time

    df_benchmark_results = pd.DataFrame(benchmark_results)

    if verbose:
        print(f"Total execution time: {total_time / 60:.2f} minutes")
        print(f"Total basic blocks: {len(df_benchmark):,}")
        print(f"Total evaluations: {len(df_benchmark_results):,}")

        if output_path is not None:
            print(f"Results saved to: {output_path}")

    return df_benchmark_results


# ============================================================
# 3. BENCHMARK PERFORMANCE COMPARISON
# ============================================================

def prepare_comparison(df_benchmark_results, baseline_name="Forced-Stall A*"):
    df_comparison = df_benchmark_results.copy()

    # Extract baseline scheduler results
    df_baseline = df_comparison[df_comparison["model"] == baseline_name][[
        "block_id",
        "expanded_states",
        "execution_time",
        "status"
    ]].rename(columns={
        "expanded_states": "baseline_expanded",
        "execution_time": "baseline_time",
        "status": "baseline_status"
    })

    # Verify that the selected baseline exists
    if df_baseline.empty:
        raise ValueError(f"Baseline '{baseline_name}' not found.")

    # Match results by basic block
    df_comparison = df_comparison.merge(
        df_baseline,
        on="block_id",
        how="left",
        validate="many_to_one"
    )

    # Search state reduction
    df_comparison["state_reduction"] = (
            1 - df_comparison["expanded_states"]
            / df_comparison["baseline_expanded"]
    )

    df_comparison["state_reduction_pct"] = (
            df_comparison["state_reduction"] * 100
    )

    # Scheduler execution speedup
    df_comparison["search_speedup"] = (
            df_comparison["baseline_time"]
            / df_comparison["execution_time"]
    )

    # Difference from known optimal solution
    df_comparison["additional_stalls"] = (
            df_comparison["scheduled_stalls"]
            - df_comparison["optimal_stalls"]
    )

    df_comparison["additional_cycles"] = (
            df_comparison["scheduled_cycles"]
            - df_comparison["optimal_cycles"]
    )

    # Search completion and optimality
    df_comparison["completed"] = (
            df_comparison["status"] == "goal"
    )

    df_comparison["is_optimal"] = (
            df_comparison["completed"]
            & (df_comparison["additional_cycles"] == 0)
    )

    return df_comparison


# ============================================================
# 4. SCHEDULER PERFORMANCE AGGREGATION
# ============================================================

def summarize_scheduler_results(df_comparison, baseline_name="Forced-Stall A*"):
    df_scheduler_summary = df_comparison.groupby("model", sort=False).agg(
        total_blocks=("block_id", "count"),
        completed_blocks=("completed", "sum"),
        optimal_blocks=("is_optimal", "sum"),

        mean_expanded=("expanded_states", "mean"),
        median_expanded=("expanded_states", "median"),
        total_expanded=("expanded_states", "sum"),

        mean_time=("execution_time", "mean"),
        total_time=("execution_time", "sum"),

        mean_state_reduction=("state_reduction_pct", "mean"),
        median_state_reduction=("state_reduction_pct", "median"),

        mean_additional_stalls=("additional_stalls", "mean"),
        max_additional_stalls=("additional_stalls", "max")
    )

    # Completion rate
    df_scheduler_summary["completion_rate"] = (
            df_scheduler_summary["completed_blocks"] / df_scheduler_summary["total_blocks"] * 100)

    # Optimality rate among completed searches
    df_scheduler_summary["optimality_rate"] = (
            df_scheduler_summary["optimal_blocks"] / df_scheduler_summary["completed_blocks"] * 100)

    # Select reference baseline
    baseline = df_scheduler_summary.loc[baseline_name]

    # Aggregate state reduction
    df_scheduler_summary["aggregate_state_reduction"] = (1 - df_scheduler_summary["mean_expanded"] / baseline[
        "mean_expanded"]) * 100

    # State reduction factor
    df_scheduler_summary["state_reduction_factor"] = (baseline["mean_expanded"] / df_scheduler_summary["mean_expanded"])

    # Search execution speedup
    df_scheduler_summary["search_speedup"] = (baseline["total_time"] / df_scheduler_summary["total_time"])

    return df_scheduler_summary


# ============================================================
# 5. END-TO-END GAIN AND BREAK-EVEN ANALYSIS
# ============================================================

def evaluate_break_even(
        df_summary,
        data_generation_time,
        training_time,
        baseline_name="Forced-Stall A*",
        model_name="MLP Regressor A*"
):
    baseline = df_summary.loc[baseline_name]
    model = df_summary.loc[model_name]

    baseline_time = baseline["mean_time"]
    model_time = model["mean_time"]

    # Net execution time saved per attempted block
    gain_per_use = baseline_time - model_time

    # Mean expanded states saved per block
    states_saved = (
            baseline["mean_expanded"] -
            model["mean_expanded"]
    )

    # Aggregate state reduction
    state_reduction = (
                              1 - model["total_expanded"] /
                              baseline["total_expanded"]
                      ) * 100

    # Initial computational investment
    initial_cost = data_generation_time + training_time

    # Break-even uses
    break_even = (
        initial_cost / gain_per_use
        if gain_per_use > 0
        else np.inf
    )

    break_even_metrics = {
        "Initial computational cost (s)": initial_cost,
        "Baseline time per block (s)": baseline_time,
        "MLP time per block (s)": model_time,
        "Net time saved per block (s)": gain_per_use,
        "Mean states saved per block": states_saved,
        "Total state reduction (%)": state_reduction,
        "Search speedup (x)": baseline_time / model_time,
        "Break-even uses": break_even
    }

    return pd.DataFrame(
        break_even_metrics.items(),
        columns=["Metric", "Value"]
    )


# ============================================================
# SCALABILITY EVALUATION
# ============================================================

def evaluate_scalability(df_scalability_blocks, selected_models,
                         max_expansions=100000, output_path="results/scalability_results.csv",
                         resume=True, verbose=True):
    # Prepare output directory
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

    # Resume an interrupted experiment
    if resume and output_path is not None and output_path.exists():
        scalability_results = (pd.read_csv(output_path).to_dict("records"))

    else:
        scalability_results = []

    # Identify previously completed evaluations
    completed_runs = {(row["block_id"], row["model"]) for row in scalability_results}

    start_time = perf_counter()

    total_runs = (len(df_scalability_blocks) * len(selected_models))

    with tqdm(total=total_runs, initial=len(completed_runs), desc="Scalability evaluation",
              disable=not verbose) as progress:

        for entry in df_scalability_blocks.to_dict("records"):

            for name, (model, model_scaler) in selected_models.items():

                run_id = (entry["block_id"], name)

                # Skip previously evaluated runs
                if run_id in completed_runs:
                    continue

                progress.set_postfix({"N": entry["instruction_count"], "model": name})

                # Evaluate scheduler
                result = evaluate_scheduler(
                    instructions=entry["instructions"],
                    model_name=name,
                    model=model,
                    model_scaler=model_scaler,
                    max_expansions=max_expansions
                )

                # Include block metadata
                result["block_id"] = entry["block_id"]
                result["dependency_prob"] = entry["dependency_prob"]

                scalability_results.append(result)

                # Save incremental results
                if output_path is not None:
                    pd.DataFrame(scalability_results).to_csv(output_path, index=False)

                completed_runs.add(run_id)

                progress.update(1)

    total_time = perf_counter() - start_time

    df_scalability_results = pd.DataFrame(scalability_results)

    if verbose:
        print(f"Execution time: {total_time / 60:.2f} minutes")
        print(f"Total basic blocks: {len(df_scalability_blocks):,}")
        print(f"Total evaluations: {len(df_scalability_results):,}")

        if output_path is not None:
            print(f"Results saved to: {output_path}")

    return df_scalability_results


# ============================================================
# SCALABILITY PERFORMANCE AGGREGATION
# ============================================================

def summarize_scalability_results(df_scalability_results):
    """
    Aggregate scheduling performance across scalability
    benchmark blocks.

    Since optimal scheduling costs are unknown, optimality
    can only be established for zero-stall schedules.
    """

    df_results = df_scalability_results.copy()

    # Search completion
    df_results["completed"] = (df_results["status"] == "goal")

    # Guaranteed optimality through zero-stall schedules
    df_results["zero_stall_optimal"] = (
            df_results["completed"]
            & (df_results["scheduled_stalls"] == 0))

    # Aggregate scheduling performance
    df_scalability_summary = df_results.groupby("model", sort=False).agg(
        total_blocks=("block_id", "count"),
        completed_blocks=("completed", "sum"),
        zero_stall_optimal_blocks=("zero_stall_optimal", "sum"),

        mean_expanded=("expanded_states", "mean"),
        median_expanded=("expanded_states", "median"),
        total_expanded=("expanded_states", "sum"),

        mean_time=("execution_time", "mean"),
        total_time=("execution_time", "sum"),

        mean_stalls=("scheduled_stalls", "mean"),
        max_stalls=("scheduled_stalls", "max"),

        mean_speedup=("speedup", "mean")
    )

    # Search completion rate
    df_scalability_summary["completion_rate"] = (
            df_scalability_summary["completed_blocks"] / df_scalability_summary["total_blocks"] * 100)

    # Guaranteed optimality rate
    df_scalability_summary["zero_stall_optimal_rate"] = (
            df_scalability_summary["zero_stall_optimal_blocks"] / df_scalability_summary["total_blocks"] * 100)

    return df_scalability_summary


# ============================================================
# OPTIMALITY DISTRIBUTION
# ============================================================

def summarize_optimality(df_comparison):
    """
    Summarize the distribution of additional stalls
    among successfully completed searches.
    """

    completed = df_comparison["completed"]

    df_optimality = pd.crosstab(
        df_comparison.loc[completed, "model"],
        df_comparison.loc[completed, "additional_stalls"],
        margins=True)

    return df_optimality


# ============================================================
# SUBOPTIMAL SCHEDULE ANALYSIS
# ============================================================

def get_suboptimal_schedules(df_comparison):
    """
    Identify successfully completed searches that
    did not produce an optimal instruction schedule.
    """

    df_suboptimal = df_comparison[
        df_comparison["completed"]
        & ~df_comparison["is_optimal"]
        ]

    return df_suboptimal[[
        "block_id",
        "model",
        "instruction_count",
        "optimal_stalls",
        "scheduled_stalls",
        "additional_stalls",
        "expanded_states",
        "state_reduction_pct"
    ]].copy()


# ============================================================
# SCHEDULER PERFORMANCE BY INSTRUCTION COUNT
# ============================================================

def summarize_by_instruction_count(df_comparison):
    """
    Aggregate scheduling performance by basic block size
    and scheduling algorithm.
    """

    df_size_summary = df_comparison.groupby(["instruction_count", "model"], sort=False).agg(
        total_blocks=("block_id", "count"),
        completed_blocks=("completed", "sum"),
        optimal_blocks=("is_optimal", "sum"),

        mean_expanded=("expanded_states", "mean"),
        median_expanded=("expanded_states", "median"),

        mean_time=("execution_time", "mean"),
        median_time=("execution_time", "median"),

        mean_state_reduction=("state_reduction_pct", "mean"),
        median_state_reduction=("state_reduction_pct", "median"),

        mean_additional_stalls=("additional_stalls", "mean")
    ).reset_index()

    # Search completion rate
    df_size_summary["completion_rate"] = (df_size_summary["completed_blocks"] / df_size_summary["total_blocks"] * 100)

    # Optimality rate among completed searches
    # Optimality rate among completed searches
    df_size_summary["optimality_rate"] = (
            df_size_summary["optimal_blocks"]
            / df_size_summary["completed_blocks"].replace(0, np.nan)
            * 100
    )

    return df_size_summary


def evaluate_feature_importance(model, scaler, X_test,
                                y_test, n_repeats=10, random_state=42):
    """
    Evaluate permutation feature importance using overall MAE
    and MAE for observations with positive remaining stalls.
    """

    # Retrieve original feature names and order
    attribution_features = list(scaler.feature_names_in_)

    # Prepare testing data
    X_attribution = (X_test[attribution_features].copy().reset_index(drop=True))

    y_attribution = np.asarray(y_test).ravel()

    # Identify observations with positive remaining stalls
    positive_mask = y_attribution > 0

    # Baseline predictions
    y_pred_full = model.predict(scaler.transform(X_attribution))

    y_pred_full = np.maximum(y_pred_full, 0)

    # Baseline metrics
    baseline_mae = mean_absolute_error(y_attribution, y_pred_full)

    baseline_mae_positive = mean_absolute_error(y_attribution[positive_mask], y_pred_full[positive_mask])

    print(f"Number of features:    {len(attribution_features)}")
    print(f"Baseline MAE:          {baseline_mae:.6f}")
    print(f"Baseline MAE Positive: {baseline_mae_positive:.6f}")
    print(f"Testing observations:  {len(y_attribution):,}")
    print(f"Positive observations: {positive_mask.sum():,}")

    # Permutation feature importance
    rng = np.random.default_rng(random_state)

    attribution_results = []

    for feature in tqdm(attribution_features, desc="Feature Attribution"):
        for repeat in range(n_repeats):
            # Copy original testing data
            X_permuted = X_attribution.copy()

            # Shuffle only the selected feature
            X_permuted[feature] = rng.permutation(X_attribution[feature].to_numpy())

            # Generate predictions
            y_pred = model.predict(scaler.transform(X_permuted))

            y_pred = np.maximum(y_pred, 0)

            # Calculate prediction errors
            mae = mean_absolute_error(y_attribution, y_pred)

            mae_positive = mean_absolute_error(y_attribution[positive_mask], y_pred[positive_mask])

            # Store results
            attribution_results.append({
                "feature": feature,
                "repeat": repeat,
                "mae": mae,
                "mae_positive": mae_positive,
                "importance_mae": mae - baseline_mae,
                "importance_mae_positive": (mae_positive - baseline_mae_positive)
            })

    return pd.DataFrame(attribution_results)


def summarize_feature_importance(df_attribution):
    """
    Summarize permutation feature importance across repetitions.
    """

    return (df_attribution.groupby("feature").agg(
        mean_mae=("mae", "mean"),
        mean_mae_positive=("mae_positive", "mean"),

        importance_mae=("importance_mae", "mean"),
        std_importance_mae=("importance_mae", "std"),

        importance_mae_positive=("importance_mae_positive", "mean"),
        std_importance_mae_positive=("importance_mae_positive", "std")
    ).sort_values("importance_mae", ascending=False).reset_index())


def evaluate_computational_cost(model, scaler, X_train,
                                y_train, X_test, n_inference_runs=1000, n_warmup_runs=100,
                                random_state=42):
    # Preserve original feature names and order
    features = list(scaler.feature_names_in_)

    X_train = X_train[features].copy()
    X_test = X_test[features].copy()
    y_train = np.asarray(y_train).ravel()

    # ========================================================
    # Training time
    # ========================================================

    cost_model = clone(model)
    cost_scaler = clone(scaler)

    start_time = perf_counter()

    X_train_scaled = cost_scaler.fit_transform(X_train)
    cost_model.fit(X_train_scaled, y_train)

    training_time = perf_counter() - start_time

    # ========================================================
    # Model size and trainable parameters
    # ========================================================

    weight_count = sum(w.size for w in model.coefs_)
    bias_count = sum(b.size for b in model.intercepts_)

    total_parameters = weight_count + bias_count

    parameter_memory = (sum(w.nbytes for w in model.coefs_) + sum(b.nbytes for b in model.intercepts_))

    model_size = len(pickle.dumps(model))
    scaler_size = len(pickle.dumps(scaler))

    deployment_size = model_size + scaler_size

    # ========================================================
    # Single-sample inference time
    # ========================================================

    rng = np.random.default_rng(random_state)

    sample_indices = rng.integers(0, len(X_test), size=n_inference_runs)

    inference_samples = [X_test.iloc[[i]] for i in sample_indices]

    # Warm-up
    for sample in inference_samples[:n_warmup_runs]:
        prediction = model.predict(scaler.transform(sample))
        prediction = np.maximum(prediction, 0)

    # Measure scaling, prediction, and clipping
    inference_times = []

    for sample in inference_samples:
        start_time = perf_counter()

        prediction = model.predict(scaler.transform(sample))
        prediction = np.maximum(prediction, 0)

        inference_times.append(perf_counter() - start_time)

    inference_times = np.asarray(inference_times)

    # ========================================================
    # Approximate inference memory
    # ========================================================

    sample = inference_samples[0]

    tracemalloc.start()

    prediction = model.predict(scaler.transform(sample))
    prediction = np.maximum(prediction, 0)

    _, peak_memory = tracemalloc.get_traced_memory()

    tracemalloc.stop()

    # ========================================================
    # Summarize computational costs
    # ========================================================

    cost_metrics = {
        "Training samples": len(X_train),
        "Number of features": len(features),
        "Training time (s)": training_time,
        "Trainable parameters": total_parameters,
        "Parameter memory (KB)": parameter_memory / 1024,
        "Serialized model size (KB)": model_size / 1024,
        "Serialized scaler size (KB)": scaler_size / 1024,
        "Total deployment size (KB)": deployment_size / 1024,
        "Inference runs": n_inference_runs,
        "Mean inference time (us)": (inference_times.mean() * 1e6),
        "Median inference time (us)": (np.median(inference_times) * 1e6),
        "Std inference time (us)": (inference_times.std(ddof=1) * 1e6),
        "95th percentile inference time (us)": (np.percentile(inference_times, 95) * 1e6),
        "Peak traced inference memory (KB)": (peak_memory / 1024)
    }

    return pd.DataFrame(cost_metrics.items(), columns=["Metric", "Value"])


def evaluate_label_cost(df_dataset, df_model, data_generation_time):
    generated_blocks = len(df_dataset)

    solved_blocks = (df_dataset["status"] == "goal").sum()
    labeled_states = len(df_model)

    label_cost = {
        "Data generation time (s)": data_generation_time,
        "Generated basic blocks": generated_blocks,
        "Successfully solved blocks": solved_blocks,
        "Nonterminal labeled states": labeled_states,
        "Amortized cost per solved block (s)": (
                data_generation_time / solved_blocks
        ),
        "Amortized cost per state label (ms)": (data_generation_time / labeled_states * 1000)
    }

    return pd.DataFrame(label_cost.items(), columns=["Metric", "Value"])


def evaluate_completion_cost(df_results):
    df = df_results.copy()

    df["completed"] = df["status"].eq("goal")

    summary = df.groupby("model").agg(
        total_blocks=("block_id", "count"),
        completed_blocks=("completed", "sum"),
        total_execution_time=("execution_time", "sum"),
        mean_execution_time=("execution_time", "mean")
    )

    summary["completion_rate"] = (summary["completed_blocks"] / summary["total_blocks"] * 100)

    summary["amortized_time_per_completion"] = (
            summary["total_execution_time"] / summary["completed_blocks"].replace(0, np.nan))

    return summary
