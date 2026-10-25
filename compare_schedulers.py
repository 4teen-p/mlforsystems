"""Compare the user's scheduler on text basic blocks; standard library only."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

from riscv_scheduler import RiscvScheduler


def read_block(path):
    """Read instructions, ignoring blank lines and # comments."""
    return [code for line in path.read_text(encoding="utf-8").splitlines()
            if (code := line.split("#", 1)[0].strip())]


def validate(scheduler, path, cost):
    if sorted(path) != list(range(len(scheduler.instrs))):
        raise ValueError("Missing or duplicate instructions")
    positions = {idx: pos for pos, idx in enumerate(path)}
    for source, targets in scheduler.dag.items():
        for target in targets:
            if positions[source] >= positions[target]:
                raise ValueError(f"Dependency violated: {source} -> {target}")
    if cost != scheduler.schedule_cost(path):
        raise ValueError("Returned cost differs from schedule_cost")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", default="scheduler", help="Module containing RiscvScheduler (default: scheduler)")
    parser.add_argument("--blocks", type=Path, default=Path(__file__).resolve().parent / "blocks")
    parser.add_argument("--output", type=Path, default=Path("comparison.csv"))
    parser.add_argument("--max-expansions", type=int, default=9000000)
    args = parser.parse_args()

    if args.max_expansions < 1:
        parser.error("--max-expansions must be positive")

    Scheduler = RiscvScheduler

    files = sorted(args.blocks.glob("*.txt"))

    if not files:
        parser.error(f"No .txt blocks found in {args.blocks}")
    rows = []

    for file in files:
        block = read_block(file)
        original_scheduler = Scheduler(block)
        original = tuple(range(len(block)))
        original_cost = original_scheduler.schedule_cost(original)
        original_stalls = original_scheduler.count_stalls(original)

        print(f"\n{file.name}: {len(block)} instructions; original "
              f"{original_cost} cycles, {original_stalls} stalls")

        successful_costs = []

        for label, method in [("UCS", "ucs"), ("A*", "astar_search")]:
            scheduler = Scheduler(block)
            start = perf_counter()
            path, cost, expanded, status = getattr(scheduler, method)(max_expansions=args.max_expansions)

            seconds = perf_counter() - start
            solved = status == "goal"
            stalls = None

            if solved:
                validate(scheduler, path, cost)
                stalls = scheduler.count_stalls(path)
                successful_costs.append(cost)

            rows.append(
                dict(block=file.name,
                     instructions=len(block),
                     algorithm=label, status=status,
                     original_cycles=original_cost,
                     original_stalls=original_stalls,
                     cycles=cost if solved else None, stalls=stalls,
                     cycles_saved=original_cost - cost if solved else None,
                     expanded=expanded, seconds=seconds,
                     schedule=" ".join(map(str, path)) if solved else "")
            )

            print(f"  {label}: status={status}, cycles={cost if solved else 'N/A'}, "
                  f"stalls={stalls if solved else 'N/A'}, "
                  f"expanded={expanded}, time={seconds:.6f}s")

            if solved:
                for idx in path:
                    print(f"    [{idx}] {block[idx]}")

        if len(successful_costs) == 2 and successful_costs[0] != successful_costs[1]:
            raise ValueError(f"UCS and A* costs disagree for {file.name}")

    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
