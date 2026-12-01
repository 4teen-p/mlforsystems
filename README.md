# RISC-V Instruction Scheduling Using ML-Guided A*
- Yoel Polanco
- U54474683

## 1. Project Overview

This project evaluates the use of machine learning heuristics to improve the search efficiency and scalability of an A* static RISC-V instruction scheduler. The methodology, experimental setup, and results are described in the accompanying report.

## 2. Project Files

| File | Description |
|---|---|
| `reproduce_results.py` | Main script for reproducing the experimental results. |
| `riscv_scheduler.py` | Instruction scheduler, dependency graph, pipeline model, and search algorithms. |
| `dataset_utils.py` | Dataset generation, feature extraction, and preprocessing. |
| `model_utils.py` | ML model training and evaluation. |
| `evaluation_utils.py` | Experimental evaluation and performance analysis. |
| `requirements.txt` | Required Python packages. |
| `datasets/` | Datasets and previously recorded scalability results. |

## 3. Running the Experiments

Install the required Python packages:

```bash
pip install -r requirements.txt
```

Run the main reproduction script:

```bash
python reproduce_results.py
```

By default, the script reproduces the main experiments and uses the previously recorded scalability results.

To also rerun the scalability experiments, execute:

```bash
python reproduce_results.py --scalability
```

Note that the full scalability experiment may take several hours (9 hours in my laptop).

## 4. Results

The generated experimental results are automatically saved in the `results/` directory. Refer to the accompanying report for their interpretation and discussion.