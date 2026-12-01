# Standard libraries
import random
from pathlib import Path
from time import perf_counter
import numpy as np

# Third-party libraries
import pandas as pd
from tqdm.auto import tqdm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42
TARGET_COLUMN = "optimal_remaining_stalls"
FEATURE_COLUMNS = [
    # Basic block characteristics
    "instruction_count",
    "load_count",
    "store_count",

    # Scheduling state
    "scheduled_count",
    "remaining_count",
    "remaining_load_count",
    "remaining_store_count",
    "ready_count",
    "scheduled_ratio",
    "ready_ratio",

    # Dependency graph characteristics
    "remaining_raw_count",
    "remaining_edge_count",
    "remaining_load_use_count",
    "dependency_density",
    "critical_path_length",

    # Pipeline and hazard characteristics
    "last_instruction_is_load",
    "ready_load_use_count",
    "ready_stall_free_count",
    "pending_load_consumers",
    "forced_stall"
]


# ============================================================
# 1. BASIC BLOCK GENERATION
# ============================================================

def generate_block(n, dependency_prob=0.5):
    block = []

    alu_ops = ["add", "sub", "xor", "and", "or"]

    # Registers available for computation
    registers = [f"x{i}" for i in range(1, 10)]
    registers += [f"x{i}" for i in range(13, 32)]

    # Reserved memory base registers
    base_regs = ["x10", "x11", "x12"]

    # Registers written by previous instructions
    live_regs = []

    def select_source():
        if live_regs and random.random() < dependency_prob:
            return random.choice(live_regs)

        return random.choice(registers)

    for _ in range(n):

        op = random.choices(["ALU", "addi", "lw", "sw"], weights=[0.40, 0.15, 0.30, 0.15], k=1)[0]

        if op == "ALU":
            opcode = random.choice(alu_ops)

            rd = random.choice(registers)
            rs1 = select_source()
            rs2 = select_source()

            instr = f"{opcode} {rd}, {rs1}, {rs2}"

        elif op == "addi":
            rd = random.choice(registers)
            rs1 = select_source()
            imm = random.randint(-32, 32)

            instr = f"addi {rd}, {rs1}, {imm}"

        elif op == "lw":
            rd = random.choice(registers)
            base = random.choice(base_regs)
            offset = random.choice(range(0, 32, 4))

            instr = f"lw {rd}, {offset}({base})"

        elif op == "sw":
            rs2 = select_source()
            base = random.choice(base_regs)
            offset = random.choice(range(0, 32, 4))

            instr = f"sw {rs2}, {offset}({base})"

        block.append(instr)

        # Track registers written by previous instructions
        if op != "sw":
            if rd not in live_regs:
                live_regs.append(rd)

    return block


def evaluate_block(entry, max_expansions=100000):
    from riscv_scheduler import RiscvScheduler
    block = entry["instructions"]
    scheduler = RiscvScheduler(block)

    # Original schedule
    original_schedule = list(range(len(block)))

    original_stalls = scheduler.count_stalls(original_schedule)
    original_cycles = scheduler.schedule_cost(original_schedule)

    # A* scheduling
    start_time = perf_counter()

    schedule, cost, expanded, status = scheduler.astar_search(max_expansions=max_expansions)
    execution_time = perf_counter() - start_time

    # Evaluate optimized schedule
    if status == "goal":
        optimal_stalls = scheduler.count_stalls(schedule)
        optimal_cycles = cost
        speedup = original_cycles / optimal_cycles

    else:
        optimal_stalls = np.nan
        optimal_cycles = np.nan
        speedup = np.nan

    return {
        "block_id": entry["block_id"],
        "instruction_count": len(block),
        "dependency_prob": entry["dependency_prob"],
        "original_schedule": original_schedule,
        "optimal_schedule": schedule,
        "original_stalls": original_stalls,
        "optimal_stalls": optimal_stalls,
        "original_cycles": original_cycles,
        "optimal_cycles": optimal_cycles,
        "expanded_states": expanded,
        "execution_time": execution_time,
        "speedup": speedup,
        "status": status,
        "instructions": block
    }


def generate_dataset(num_blocks=10000, min_n=4, max_n=12,
                     dependency_probs=(0.2, 0.5, 0.8), seed=42,
                     block_id_offset=0):
    random.seed(seed)
    np.random.seed(seed)

    dataset = []
    configurations = [(n, prob) for n in range(min_n, max_n + 1) for prob in dependency_probs]

    for i in range(num_blocks):
        n, prob = configurations[i % len(configurations)]
        block = generate_block(n, dependency_prob=prob)

        dataset.append({
            "block_id": block_id_offset + i,
            "instruction_count": n,
            "dependency_prob": prob,
            "instructions": block
        })

    return dataset


# ============================================================
# 2. FEATURE EXTRACTION
# ============================================================

def extract_features(scheduler, state):
    instructions = scheduler.instrs
    dag = scheduler.dag

    n = len(instructions)

    scheduled = set(state)
    remaining = set(range(n)) - scheduled

    scheduled_count = len(scheduled)
    remaining_count = len(remaining)

    last = state[-1] if state else None

    # Ready instructions
    ready = [instr for _, instr in scheduler.successors(state)]
    ready_count = len(ready)

    # Remaining dependency graph
    remaining_dag = {i: dag[i] & remaining for i in remaining}
    remaining_edge_count = sum(len(successors) for successors in remaining_dag.values())

    # Remaining RAW dependencies
    remaining_raw_count = 0
    remaining_load_use_count = 0

    for j in remaining:

        instr = instructions[j]

        # Actual operand producers
        producers = {
            producer
            for producer in instr.producers.values()
            if producer is not None}

        for i in producers & remaining:

            remaining_raw_count += 1

            if scheduler.needs_stall(i, j):
                remaining_load_use_count += 1

    # Critical path of remaining DAG
    path_lengths = {}

    # Original instruction indices are topologically ordered
    for i in sorted(remaining, reverse=True):
        path_lengths[i] = 1 + max((path_lengths[j] for j in remaining_dag[i]), default=0)

    critical_path_length = max(path_lengths.values(), default=0)

    # Pipeline hazard characteristics
    last_instruction_is_load = int(last is not None and instructions[last].instr_type == "LOAD")
    ready_load_use_count = (sum(scheduler.needs_stall(last, j) for j in ready) if last is not None else 0)
    ready_stall_free_count = ready_count - ready_load_use_count
    pending_load_consumers = 0

    if last_instruction_is_load:
        pending_load_consumers = sum(last in instructions[j].producers.values() for j in remaining)

    forced_stall = int(ready_count > 0 and ready_stall_free_count == 0)

    # Feature vector
    features = {
        # Basic block characteristics
        "instruction_count": n,
        "load_count": sum(instr.instr_type == "LOAD" for instr in instructions),
        "store_count": sum(instr.instr_type == "STORE" for instr in instructions),

        # Scheduling state
        "scheduled_count": scheduled_count,
        "remaining_count": remaining_count,
        "remaining_load_count": sum(instructions[i].instr_type == "LOAD" for i in remaining),
        "remaining_store_count": sum(instructions[i].instr_type == "STORE" for i in remaining),
        "ready_count": ready_count,
        "scheduled_ratio": (scheduled_count / n if n else 0),
        "ready_ratio": (ready_count / remaining_count if remaining_count else 0),

        # Dependency graph characteristics
        "remaining_raw_count": remaining_raw_count,
        "remaining_edge_count": remaining_edge_count,
        "remaining_load_use_count": remaining_load_use_count,
        "dependency_density": (
            2 * remaining_edge_count / (remaining_count * (remaining_count - 1)) if remaining_count > 1 else 0),
        "critical_path_length": critical_path_length,

        # Pipeline and hazard characteristics
        "last_instruction_is_load": last_instruction_is_load,
        "ready_load_use_count": ready_load_use_count,
        "ready_stall_free_count": ready_stall_free_count,
        "pending_load_consumers": pending_load_consumers,
        "forced_stall": forced_stall
    }

    return features


# ============================================================
# 3. TARGET LABEL GENERATION AND TRAINING SAMPLE EXTRACTION
# ============================================================

def extract_training_samples(entry):
    from riscv_scheduler import RiscvScheduler

    scheduler = RiscvScheduler(entry["instructions"])

    optimal_schedule = tuple(entry["optimal_schedule"])
    optimal_stalls = int(entry["optimal_stalls"])

    samples = []

    for depth in range(len(optimal_schedule) + 1):
        state = optimal_schedule[:depth]

        # Stalls already incurred
        incurred_stalls = scheduler.count_stalls(state)
        # Exact optimal remaining stalls
        target = optimal_stalls - incurred_stalls
        # Extract ML features
        features = extract_features(scheduler, state)

        samples.append({
            "block_id": entry["block_id"],
            "state": state,
            **features,
            TARGET_COLUMN: target
        })

    return samples


# ============================================================
# 4. TRAINING DATASET CONSTRUCTION
# ============================================================

def build_training_dataset(df_success, output_path="datasets/ml_training_dataset.csv",
                           verbose=True):
    training_samples = []

    start_time = perf_counter()

    for entry in tqdm(df_success.to_dict("records"), desc="Extracting training samples", disable=not verbose):
        samples = extract_training_samples(entry)
        training_samples.extend(samples)

    total_time = perf_counter() - start_time

    df_ml = pd.DataFrame(training_samples)

    # Validate the dataset
    assert df_ml[TARGET_COLUMN].ge(0).all(), ("Negative remaining stall targets detected.")

    assert df_ml.loc[df_ml["remaining_count"] == 0, TARGET_COLUMN].eq(0).all(), (
        "Completed schedules must have zero remaining stalls.")

    # Store dataset
    if output_path is not None:
        output_path = Path(output_path)

        output_path.parent.mkdir(parents=True, exist_ok=True)

        df_ml.to_csv(output_path, index=False)

    # Summary
    if verbose:
        print(f"Total basic blocks: {df_ml['block_id'].nunique():,}")
        print(f"Total training samples: {len(df_ml):,}")
        print(f"Total columns: {df_ml.shape[1]}")
        print(f"Feature extraction time: {total_time:.2f} seconds")

        if output_path is not None:
            print(f"Dataset saved to: {output_path}")

    return df_ml


# ============================================================
# 5. DATASET PARTITIONING
# ============================================================
def split_dataset(df_model, seed=SEED, verbose=True):
    # Create block-level information for stratification
    df_block_labels = (df_model.groupby("block_id")[TARGET_COLUMN].max().reset_index())

    # Split blocks: 70% training, 30% temporary
    train_blocks, temp_blocks = train_test_split(
        df_block_labels,
        test_size=0.30,
        random_state=seed,
        stratify=df_block_labels[TARGET_COLUMN]
    )

    # Split temporary blocks: 15% validation, 15% testing
    val_blocks, test_blocks = train_test_split(
        temp_blocks,
        test_size=0.50,
        random_state=seed,
        stratify=temp_blocks[TARGET_COLUMN]
    )

    # Retrieve state-level samples
    df_train = df_model[df_model["block_id"].isin(train_blocks["block_id"])].copy()

    df_val = df_model[df_model["block_id"].isin(val_blocks["block_id"])].copy()

    df_test = df_model[df_model["block_id"].isin(test_blocks["block_id"])].copy()

    # Verify that there is no block overlap
    assert set(df_train["block_id"]).isdisjoint(df_val["block_id"])
    assert set(df_train["block_id"]).isdisjoint(df_test["block_id"])
    assert set(df_val["block_id"]).isdisjoint(df_test["block_id"])

    # Summary
    if verbose:
        print("Dataset splitting completed.")
        print(f"Training blocks:   {df_train['block_id'].nunique():,}")
        print(f"Validation blocks: {df_val['block_id'].nunique():,}")
        print(f"Testing blocks:    {df_test['block_id'].nunique():,}")

    return df_train, df_val, df_test


# ============================================================
# 6. MODEL DATA PREPARATION
# ============================================================

def prepare_model_data(df_train, df_val, df_test, verbose=True):
    """
    Separate features and targets and standardize numerical
    features using statistics from the training set only.

    Returns
    -------
    dict
        Original features, scaled features, target values,
        feature names, and fitted StandardScaler.
    """

    features = FEATURE_COLUMNS
    target = TARGET_COLUMN

    # Separate features and targets
    X_train = df_train[features]
    y_train = df_train[target]

    X_val = df_val[features]
    y_val = df_val[target]

    X_test = df_test[features]
    y_test = df_test[target]

    # Feature scaling
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # Summary
    if verbose:
        print(f"Number of features: {len(features)}")
        print(f"Training shape:     {X_train.shape}")
        print(f"Validation shape:   {X_val.shape}")
        print(f"Testing shape:      {X_test.shape}")

    return {
        "features": features,
        "target": target,

        # Original features
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,

        # Scaled features
        "X_train_scaled": X_train_scaled,
        "X_val_scaled": X_val_scaled,
        "X_test_scaled": X_test_scaled,

        # Targets
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,

        # Fitted preprocessing object
        "scaler": scaler
    }


# ============================================================
# 8. BENCHMARK DATASET SELECTION
# ============================================================

def select_benchmark_blocks(
        df_success,
        df_test,
        blocks_per_size=10,
        seed=42,
        verbose=True
):
    """
    Select benchmark basic blocks from the held-out test
    partition, sampling up to a specified number of blocks
    per instruction count.
    """

    # Retrieve original basic blocks from the test partition
    test_block_ids = df_test["block_id"].unique()

    df_test_blocks = df_success[df_success["block_id"].isin(test_block_ids)].copy()

    # Sample blocks per instruction count
    df_benchmark = pd.concat([group.sample(n=min(blocks_per_size, len(group)), random_state=seed)
                              for _, group in df_test_blocks.groupby("instruction_count")], ignore_index=True)

    if verbose:
        print(f"Benchmark blocks: {len(df_benchmark)}")

        print(df_benchmark["instruction_count"].value_counts().sort_index())

    return df_benchmark
