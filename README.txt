Save your current scheduler implementation as scheduler.py in this folder.
Keep unittest.main() or example execution under an if __name__ == "__main__" guard.
Your scheduler must include the conservative memory-order constraints discussed.

Run from this folder:
    python compare_schedulers.py
    python compare_schedulers.py --max-expansions 1000000 --output comparison.csv

If your module has another filename, e.g. my_scheduler.py:
    python compare_schedulers.py --module my_scheduler

Requires Python 3.8+; no additional packages.

Included blocks:
01: ALU dependency chain, no load stalls.
02: Dependent chain with unavoidable load-use stalls.
03: Independent ALU instructions can hide a load-use stall.
04: Two loads and independent work allow stall reduction.
05: Store data forwarding versus store address dependencies.
06: Stores and loads whose memory order must be preserved.
07: Register RAW/WAR/WAW ordering constraints.
08: Eight instructions mixing loads, ALU work, and stores.

The runner prints original and scheduled costs and each resulting schedule.
It writes one CSV row per block/algorithm, including status, cycles, stalls,
cycles saved, expanded states, elapsed seconds, and scheduled indices.
Failures at the expansion limit have blank cost/stall fields.
Search timing excludes file parsing, construction, validation, and printing.
One timed run per algorithm/block is a demonstration, not a rigorous timing study.
Expanded states use the counter reported by your current implementation (including
start/goal states). Its limit-before-goal behavior remains unchanged.
Validation checks the scheduler's DAG, not full program semantics.

Both algorithms should agree on cost when both complete. Their optimal schedules
can differ. The remaining-instruction-count heuristic is weak, and the current
heap tie-breaking may cause A* to expand as many or more states on some blocks.
A* is not guaranteed to be faster on these small examples.

No scheduler implementation is bundled: this runner evaluates your own code.
