from time import perf_counter

from riscv_scheduler import RiscvScheduler


def check_schedule(scheduler, schedule):
    """Check instruction completeness and dependency ordering."""
    assert sorted(schedule) == list(range(len(scheduler.instrs))), (
        "Schedule has missing or duplicate instructions"
    )

    positions = {idx: pos for pos, idx in enumerate(schedule)}

    for predecessor, successors in scheduler.dag.items():
        for successor in successors:
            assert positions[predecessor] < positions[successor], (
                f"Instruction {predecessor} must precede {successor}"
            )


def run_tests():
    # name, instructions, original stalls, minimum stalls
    cases = [
        ("Empty block", [], 0, 0),

        ("ALU forwarding", [
            "add x1, x2, x3",
            "sub x4, x1, x5",
        ], 0, 0),

        ("Unavoidable load-use stall", [
            "lw x1, 0(x2)",
            "add x3, x1, x4",
        ], 1, 1),

        ("Reordering removes a stall", [
            "lw x1, 0(x2)",
            "add x3, x1, x4",
            "addi x5, x6, 1",
        ], 1, 0),

        ("Load to store address", [
            "lw x1, 0(x2)",
            "sw x3, 0(x1)",
        ], 1, 1),

        ("Load to store data", [
            "lw x1, 0(x2)",
            "sw x1, 0(x3)",
        ], 0, 0),

        ("Load to both store operands", [
            "lw x1, 0(x2)",
            "sw x1, 0(x1)",
        ], 1, 1),

        ("Load into x0", [
            "lw x0, 0(x2)",
            "add x3, x0, x4",
        ], 0, 0),

        ("Two stalls removed", [
            "lw x1, 0(x10)",
            "add x2, x1, x11",
            "lw x3, 4(x10)",
            "add x4, x3, x12",
        ], 2, 0),

        ("Store must precede load", [
            "sw x1, 0(x2)",
            "lw x3, 0(x2)",
            "add x4, x3, x5",
        ], 1, 1),

        ("Independent Instructions", [
            "lw x1, 0(x10)",
            "add x2, x1, x20",
            "lw x3, 4(x10)",
            "sub x4, x3, x21",
            "addi x11, x11, 1",
            "xor x12, x13, x14",
            "add x5, x2, x4",
            "sw x5, 0(x28)",
        ], 2, 0),
    ]

    for name, block, original_stalls, min_stalls in cases:
        scheduler = RiscvScheduler(block)
        original = tuple(range(len(block)))
        cycles = len(block) + 4 if block else 0

        assert scheduler.count_stalls(original) == original_stalls, name
        assert scheduler.schedule_cost(original) == (cycles + original_stalls), name

        print(f"\n{name}")
        print(f"Original: cycles={scheduler.schedule_cost(original)}, stalls={original_stalls}")

        for label, search in [("UCS", scheduler.ucs), ("A*", scheduler.astar_search), ]:
            start = perf_counter()
            path, cost, expanded, status = search(max_expansions=100000)
            elapsed = perf_counter() - start

            assert status == "goal", f"{name}: {label} returned {status}"
            check_schedule(scheduler, path)

            assert cost == scheduler.schedule_cost(path), f"{name}: {label} returned an incorrect cost"
            assert cost == cycles + min_stalls, (
                f"{name}: {label} expected {cycles + min_stalls} cycles, got {cost}")

            print(
                f"{label}: cycles={cost}, "
                f"stalls={scheduler.count_stalls(path)}, "
                f"expanded={expanded}, time={elapsed:.6f}s"
            )

            for idx in path:
                print(f"    [{idx}] {scheduler.instrs[idx].text}")
            print(scheduler.dag)

    # Each pair should have an ordering edge from 0 to 1.
    dependency_cases = {
        "RAW": [
            "add x1, x2, x3",
            "sub x4, x1, x5",
        ],
        "WAR": [
            "add x4, x1, x2",
            "addi x1, x3, 1",
        ],
        "WAW": [
            "add x1, x2, x3",
            "sub x1, x4, x5",
        ],
        "Store-load memory order": [
            "sw x1, 0(x2)",
            "lw x3, 0(x2)",
        ],
        "Load-store memory order": [
            "lw x1, 0(x2)",
            "sw x3, 0(x2)",
        ],
        "Store-store memory order": [
            "sw x1, 0(x2)",
            "sw x3, 0(x2)",
        ],
    }

    for name, block in dependency_cases.items():
        scheduler = RiscvScheduler(block)

        assert 1 in scheduler.dag[0], f"Missing edge: {name}"

        assert {
                   instr for _, instr in scheduler.successors(())
               } == {0}, name

        assert {
                   instr for _, instr in scheduler.successors((0,))
               } == {1}, name

        assert set(scheduler.successors((0, 1))) == set(), name

    # Independent loads should have no ordering constraint.
    scheduler = RiscvScheduler([
        "lw x1, 0(x2)",
        "lw x3, 4(x2)",
    ])

    assert scheduler.dag == {0: set(), 1: set()}

    assert {
               instr for _, instr in scheduler.successors(())
           } == {0, 1}

    # Writing x0 should not create a register dependency.
    scheduler = RiscvScheduler([
        "addi x0, x2, 1",
        "add x3, x0, x4",
    ])

    assert scheduler.dag == {0: set(), 1: set()}

    print("\nAll tests passed.")


run_tests()


run_tests()
