import unittest

from riscv_scheduler import RiscvScheduler


class TestRiscvScheduler(unittest.TestCase):

    def setUp(self):
        # name, block, original stalls, optimal stalls
        self.cases = [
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
        ]

        self.dependency_cases = {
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

    def assert_valid_schedule(self, scheduler, schedule):
        """Check completeness and dependency ordering."""
        self.assertEqual(sorted(schedule), list(range(len(scheduler.instrs))),
                         "Schedule has missing or duplicate instructions", )

        positions = {idx: pos for pos, idx in enumerate(schedule)}

        for predecessor, successors in scheduler.dag.items():
            for successor in successors:
                self.assertLess(positions[predecessor], positions[successor],
                                f"{predecessor} must precede {successor}", )

    def test_original_stalls(self):
        for name, block, original_stalls, _ in self.cases:
            with self.subTest(case=name):
                scheduler = RiscvScheduler(block)
                schedule = tuple(range(len(block)))

                self.assertEqual(scheduler.count_stalls(schedule), original_stalls, )

    def test_original_cost(self):
        for name, block, original_stalls, _ in self.cases:
            with self.subTest(case=name):
                scheduler = RiscvScheduler(block)
                schedule = tuple(range(len(block)))
                expected = (len(block) + 4 + original_stalls if block else 0)

                self.assertEqual(scheduler.schedule_cost(schedule), expected, )

    def check_search(self, method):
        """Check a search algorithm against every shared case."""
        for name, block, _, optimal_stalls in self.cases:
            with self.subTest(case=name, algorithm=method):
                scheduler = RiscvScheduler(block)
                search = getattr(scheduler, method)

                path, cost, expanded, status = search(max_expansions=100000)

                self.assertEqual(status, "goal")
                self.assertIsNotNone(path)
                self.assert_valid_schedule(scheduler, path)

                expected = (len(block) + 4 + optimal_stalls if block else 0)

                self.assertEqual(cost, expected)
                self.assertEqual(cost, scheduler.schedule_cost(path))
                self.assertEqual(scheduler.count_stalls(path), optimal_stalls, )

    def test_ucs(self):
        self.check_search("ucs")

    def test_astar(self):
        self.check_search("astar_search")

    def test_required_dependencies(self):
        for name, block in self.dependency_cases.items():
            with self.subTest(dependency=name):
                scheduler = RiscvScheduler(block)
                self.assertIn(1, scheduler.dag[0])

    def test_successors_respect_dependencies(self):
        for name, block in self.dependency_cases.items():
            with self.subTest(dependency=name):
                scheduler = RiscvScheduler(block)

                self.assertEqual(
                    {instr for _, instr in scheduler.successors(())},
                    {0}
                )
                self.assertEqual(
                    {instr for _, instr in scheduler.successors((0,))},
                    {1}
                )
                self.assertEqual(
                    set(scheduler.successors((0, 1))),
                    set()
                )

    def test_independent_loads_can_reorder(self):
        scheduler = RiscvScheduler([
            "lw x1, 0(x2)",
            "lw x3, 4(x2)",
        ])

        self.assertEqual(scheduler.dag, {0: set(), 1: set()})

        self.assertEqual(
            {instr for _, instr in scheduler.successors(())},
            {0, 1}
        )

    def test_writing_x0_creates_no_register_dependency(self):
        scheduler = RiscvScheduler([
            "addi x0, x2, 1",
            "add x3, x0, x4",
        ])

        self.assertEqual(scheduler.dag, {0: set(), 1: set()})

    def test_multiple_dependency_types_create_one_edge(self):
        scheduler = RiscvScheduler([
            "add x1, x1, x2",
            "sub x1, x1, x3",
        ])

        self.assertEqual(scheduler.dag, {0: {1}, 1: set()})


if __name__ == "__main__":
    unittest.main(verbosity=2)
