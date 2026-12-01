# ============================================================
# 1. IMPORTS AND EXPERIMENTAL CONFIGURATION
# ============================================================

import argparse
from pathlib import Path
from ast import literal_eval
from time import perf_counter

import numpy as np
import pandas as pd

from dataset_utils import (
    split_dataset,
    prepare_model_data,
    select_benchmark_blocks
)

from model_utils import (
    calculate_metrics,
    predict_zero,
    predict_forced_stall,
    train_linear_regression,
    train_decision_tree,
    train_random_forest,
    train_mlp,
    measure_inference_time
)

from evaluation_utils import (
    evaluate_benchmark,
    evaluate_scalability,
    prepare_comparison,
    summarize_scheduler_results,
    summarize_by_instruction_count,
    summarize_optimality,
    get_suboptimal_schedules,
    summarize_scalability_results,
    get_hardware_specs,
    evaluate_computational_cost,
    evaluate_label_cost,
    evaluate_break_even,
    evaluate_completion_cost,
    evaluate_feature_importance,
    summarize_feature_importance
)

SEED = 42
MAX_EXPANSIONS = 100000
BLOCKS_PER_SIZE = 10
INFERENCE_SAMPLES = 1000

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "datasets"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Recorded original data generation cost
DATA_GENERATION_TIME = 27 * 60


def parse_arguments():
    parser = argparse.ArgumentParser(description="Reproduce RISC-V ML scheduling experiments.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--scalability", action="store_true", help="Run main and scalability experiments.")
    modes.add_argument("--scalability-only", action="store_true", help="Run only the scalability experiment.")
    parser.add_argument("--resume", action="store_true", help="Resume the scalability experiment.")
    args = parser.parse_args()
    if args.resume and not (args.scalability or args.scalability_only):
        parser.error("--resume requires --scalability or --scalability-only")
    return args


def main():
    args = parse_arguments()
    run_benchmark = not args.scalability_only
    run_scalability = args.scalability or args.scalability_only
    experiment_start = perf_counter()

    # ========================================================
    # 2. LOAD SAVED DATASETS
    # ========================================================

    print("\n" + "=" * 60)
    print("LOADING DATASETS")
    print("=" * 60)

    df_model = pd.read_csv(DATA_DIR / "ml_training_dataset.csv")
    df_model = df_model.loc[df_model["remaining_count"] > 0].copy()
    df_dataset = pd.read_csv(DATA_DIR / "block_results.csv")
    df_success = pd.read_csv(DATA_DIR / "successful_blocks.csv")
    df_scalability_blocks = pd.read_csv(DATA_DIR / "scalability_blocks.csv")

    # Convert serialized instructions into Python lists
    df_success["instructions"] = (df_success["instructions"].apply(literal_eval))
    df_scalability_blocks["instructions"] = (df_scalability_blocks["instructions"].apply(literal_eval))

    print(f"Labeled states: {len(df_model):,}")
    print(f"Successfully solved blocks: {len(df_success):,}")
    print(f"Scalability blocks: {len(df_scalability_blocks):,}")

    # ========================================================
    # 3. DATASET SPLITTING AND PREPROCESSING
    # ========================================================

    print("\n" + "=" * 60)
    print("DATASET PREPARATION")
    print("=" * 60)

    df_train, df_val, df_test = split_dataset(df_model, seed=SEED)

    data = prepare_model_data(df_train, df_val, df_test)

    X_train = data["X_train"]
    X_test = data["X_test"]

    X_train_scaled = data["X_train_scaled"]
    X_test_scaled = data["X_test_scaled"]

    y_train = data["y_train"]
    y_test = data["y_test"]

    scaler = data["scaler"]

    # ========================================================
    # 4. MODEL TRAINING
    # ========================================================

    print("\n" + "=" * 60)
    print("MODEL TRAINING")
    print("=" * 60)

    lr_model, lr_training_time = train_linear_regression(X_train_scaled, y_train)

    if run_benchmark:
        dt_model, dt_training_time = train_decision_tree(X_train, y_train)
        rf_model, rf_training_time = train_random_forest(X_train, y_train)

    mlp_model, mlp_training_time = train_mlp(X_train_scaled, y_train)

    if run_benchmark:
        df_training_times = pd.DataFrame({
            "model": [
                "Linear Regression",
                "Decision Tree",
                "Random Forest",
                "MLP Regressor"
            ],
            "training_time": [
                lr_training_time,
                dt_training_time,
                rf_training_time,
                mlp_training_time
            ]
        })

        print("\nModel Training Times")
        print(df_training_times.round(6).to_string(index=False))

        df_training_times.to_csv(RESULTS_DIR / "training_times.csv", index=False)

        # ========================================================
        # 5. PREDICTION PERFORMANCE EVALUATION
        # ========================================================

        print("\n" + "=" * 60)
        print("PREDICTION PERFORMANCE EVALUATION")
        print("=" * 60)

        predictions = {
            "Zero Predictor": predict_zero(X_test),
            "Forced Stall Predictor": predict_forced_stall(X_test),
            "Linear Regression": np.maximum(lr_model.predict(X_test_scaled), 0),
            "Decision Tree": dt_model.predict(X_test),
            "Random Forest": rf_model.predict(X_test),
            "MLP Regressor": np.maximum(mlp_model.predict(X_test_scaled), 0)
        }

        prediction_results = []

        for name, y_pred in predictions.items():
            metrics = calculate_metrics(y_test, y_pred)
            prediction_results.append({"model": name, **metrics})

        df_model_comparison = pd.DataFrame(prediction_results)

        print("\nModel Prediction Performance")
        print(df_model_comparison.round(6).to_string(index=False))

        df_model_comparison.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

        # ========================================================
        # 6. MODEL INFERENCE TIME EVALUATION
        # ========================================================

        print("\n" + "=" * 60)
        print("MODEL INFERENCE TIME EVALUATION")
        print("=" * 60)

        inference_models = {
            "Linear Regression": (lr_model, X_test_scaled),
            "Decision Tree": (dt_model, X_test),
            "Random Forest": (rf_model, X_test),
            "MLP Regressor": (mlp_model, X_test_scaled)
        }

        inference_results = []

        for name, (model, X) in inference_models.items():
            inference_time = measure_inference_time(model, X, n_samples=INFERENCE_SAMPLES)
            inference_results.append({"model": name, "inference_time": inference_time})

        df_inference_times = pd.DataFrame(inference_results)

        print("\nModel Inference Times")
        print(df_inference_times.round(6).to_string(index=False))

        df_inference_times.to_csv(RESULTS_DIR / "inference_times.csv", index=False)

    if run_benchmark:
        # ========================================================
        # 7. BENCHMARK BLOCK SELECTION
        # ========================================================

        print("\n" + "=" * 60)
        print("BENCHMARK BLOCK SELECTION")
        print("=" * 60)

        df_benchmark = select_benchmark_blocks(
            df_success,
            df_test,
            blocks_per_size=BLOCKS_PER_SIZE,
            seed=SEED
        )

        # Verify benchmark integrity
        assert set(df_benchmark["block_id"]).issubset(set(df_test["block_id"]))
        assert set(df_benchmark["block_id"]).isdisjoint(set(df_train["block_id"]))
        assert set(df_benchmark["block_id"]).isdisjoint(set(df_val["block_id"]))
        assert df_benchmark["block_id"].is_unique

        df_benchmark.to_csv(RESULTS_DIR / "benchmark_blocks.csv", index=False)

        # ========================================================
        # 8. SCHEDULER BENCHMARK EVALUATION
        # ========================================================

        print("\n" + "=" * 60)
        print("SCHEDULER BENCHMARK EVALUATION")
        print("=" * 60)

        benchmark_models = {
            "Manual A*": (None, None),
            "Linear Regression A*": (lr_model, scaler),
            "MLP Regressor A*": (mlp_model, scaler),
            "UCS": (None, None),
            "Forced-Stall A*": (None, None)
        }

        df_benchmark_results = evaluate_benchmark(
            df_benchmark,
            benchmark_models,
            max_expansions=MAX_EXPANSIONS,
            output_path=(RESULTS_DIR / "scheduler_benchmark_results.csv"),
            verbose=True)

        assert len(df_benchmark_results) == (len(df_benchmark) * len(benchmark_models))

        # ========================================================
        # 9. SCHEDULER PERFORMANCE ANALYSIS
        # ========================================================

        print("\n" + "=" * 60)
        print("SCHEDULER PERFORMANCE ANALYSIS")
        print("=" * 60)

        # Compare against Forced-Stall A*
        baseline_name = "Forced-Stall A*"

        df_comparison = prepare_comparison(df_benchmark_results, baseline_name=baseline_name)
        df_scheduler_summary = summarize_scheduler_results(df_comparison, baseline_name=baseline_name)
        df_size_summary = summarize_by_instruction_count(df_comparison)
        df_optimality = summarize_optimality(df_comparison)
        df_suboptimal = get_suboptimal_schedules(df_comparison)

        print("\nScheduler Performance Summary")
        print(df_scheduler_summary.T.round(6).to_string())

        print("\nScheduler Performance by Instruction Count")
        print(df_size_summary.round(6).to_string(index=False))

        print("\nOptimality Distribution")
        print(df_optimality.to_string())

        print("\nSuboptimal Schedules")
        print(df_suboptimal.round(6).to_string(index=False))

        # Save benchmark analysis
        df_comparison.to_csv(RESULTS_DIR / "scheduler_comparison.csv", index=False)
        df_scheduler_summary.to_csv(RESULTS_DIR / "scheduler_summary.csv")
        df_size_summary.to_csv(RESULTS_DIR / "scheduler_size_summary.csv", index=False)
        df_optimality.to_csv(RESULTS_DIR / "scheduler_optimality.csv")
        df_suboptimal.to_csv(RESULTS_DIR / "suboptimal_schedules.csv", index=False)

        # Main results: empirical medians and IQRs
        main_results = df_benchmark_results.groupby("model")["expanded_states"].agg(
            runs="size", median="median", spread=lambda x: x.quantile(.75) - x.quantile(.25))
        main_results["budget"] = MAX_EXPANSIONS
        # N+1 assumes the goal is counted; verify against scheduler implementation.
        bound = df_benchmark["instruction_count"] + 1
        main_results.loc["Theoretical bound"] = [np.nan, bound.median(), bound.quantile(.75) - bound.quantile(.25),
                                                 np.nan]
        main_results.to_csv(RESULTS_DIR / "main_results.csv")

        df_attribution = evaluate_feature_importance(mlp_model, scaler, X_test, y_test, n_repeats=10, random_state=SEED)
        df_attribution.to_csv(RESULTS_DIR / "feature_attribution_results.csv", index=False)
        summarize_feature_importance(df_attribution).to_csv(RESULTS_DIR / "feature_attribution_summary.csv",
                                                            index=False)

    # ========================================================
    # 10. SCALABILITY EVALUATION
    # ========================================================

    print("\n" + "=" * 60)
    print("SCALABILITY EVALUATION")
    print("=" * 60)

    if run_scalability:
        print("Warning: The full scalability experiment may require several hours.")
        scalability_models = {"Forced-Stall A*": (None, None),
                              "Manual A*": (None, None),
                              "Linear Regression A*": (lr_model, scaler),
                              "MLP Regressor A*": (mlp_model, scaler)
                              }

        df_scalability_results = evaluate_scalability(df_scalability_blocks, scalability_models,
                                                      max_expansions=MAX_EXPANSIONS,
                                                      output_path=RESULTS_DIR / "scalability_results.csv",
                                                      resume=args.resume, verbose=True)

        assert len(df_scalability_results) == (len(df_scalability_blocks) * len(scalability_models))

    else:
        print("Skipping scalability searches; loading previously recorded results.")
        df_scalability_results = pd.read_csv(DATA_DIR / "scalability_results.csv")
        print(f"Loaded {len(df_scalability_results):,} previously recorded results.")

    # ========================================================
    # 11. SCALABILITY PERFORMANCE ANALYSIS
    # ========================================================

    print("\n" + "=" * 60)
    print("SCALABILITY PERFORMANCE ANALYSIS")
    print("=" * 60)

    expected = {(b, m) for b in df_scalability_blocks["block_id"] for m in
                ("Manual A*", "Forced-Stall A*", "Linear Regression A*", "MLP Regressor A*")}
    actual = set(zip(df_scalability_results["block_id"], df_scalability_results["model"]))
    if actual != expected or len(df_scalability_results) != len(expected):
        raise ValueError("Scalability results must contain exactly one run per block and method (288 total).")

    df_scalability_summary = summarize_scalability_results(df_scalability_results)

    print("\nScalability Performance Summary")
    print(df_scalability_summary.T.round(6).to_string())

    df_scalability_summary.to_csv(RESULTS_DIR / "scalability_summary.csv")

    # ========================================================
    # 12. DATA GENERATION COST
    # ========================================================

    print("\n" + "=" * 60)
    print("DATA GENERATION COST")
    print("=" * 60)

    df_label_cost = evaluate_label_cost(df_dataset, df_model, DATA_GENERATION_TIME)
    df_label_cost.to_csv(RESULTS_DIR / "data_generation_cost.csv", index=False)
    print(df_label_cost.to_string(index=False))

    df_completion_cost = evaluate_completion_cost(df_scalability_results)
    df_completion_cost.to_csv(RESULTS_DIR / "completion_cost.csv")
    print(df_completion_cost.T.round(6).to_string())

    get_hardware_specs().to_csv(RESULTS_DIR / "hardware_specs.csv", index=False)

    if run_benchmark:
        df_cost_metrics = evaluate_computational_cost(
            mlp_model, scaler, X_train, y_train, X_test,
            n_inference_runs=INFERENCE_SAMPLES, n_warmup_runs=100, random_state=SEED)

        df_cost_metrics.to_csv(RESULTS_DIR / "computational_cost.csv", index=False)
        training_time = df_cost_metrics.set_index("Metric").loc["Training time (s)", "Value"]
        df_break_even = evaluate_break_even(df_scheduler_summary, DATA_GENERATION_TIME, training_time,
                                            baseline_name="Forced-Stall A*", model_name="MLP Regressor A*")
        df_break_even.to_csv(RESULTS_DIR / "break_even.csv", index=False)
        print(df_break_even.round(6).to_string(index=False))

    # ========================================================
    # 14. FINAL EXECUTION SUMMARY
    # ========================================================

    total_time = perf_counter() - experiment_start

    print("\n" + "=" * 60)
    print("EXPERIMENTAL REPRODUCTION COMPLETED")
    print("=" * 60)

    if run_benchmark:
        print(f"Benchmark searches: {len(df_benchmark_results):,}")
    else:
        print("Main benchmark: Skipped")

    if run_scalability:
        print(f"Scalability search results: {len(df_scalability_results):,}")
    else:
        print(f"Previously recorded scalability results: {len(df_scalability_results):,}")

    print(f"Total execution time: {total_time / 60:.2f} minutes")
    print(f"Results saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
