import heapq
import itertools
import math


class Instruction:
    def __init__(self, idx, text, op, rd, rs1, rs2, instr_type=None, offset=None):
        self.idx = idx  # instruction index in the block
        self.text = text  # original text
        self.op = op  # opcode
        self.rd = rd  # destination register (may be None)
        self.rs1 = rs1  # source register 1 (may be None)
        self.rs2 = rs2  # source register 2 (may be None)
        self.offset = offset
        self.instr_type = instr_type

        # Source register -> producing instruction index.
        # None means the value comes from outside this block or is x0.
        self.producers = {}

    def reads(self):
        return {r for r in [self.rs1, self.rs2] if r is not None}

    def writes(self):
        return {self.rd} if self.rd not in {None, "x0"} else set()

    def __repr__(self):
        return f"{self.idx}: {self.text}"


def parse_riscv(instr_text, idx):
    """
    Very small parser for ALU, load, store, and immediate instructions.
    Assumes well-formed RISC-V syntax.
    """
    parts = instr_text.replace(",", " ").split()
    op = parts[0]

    # ALU ops: add rd rs1 rs2
    if op in ["add", "sub", "and", "or", "xor"]:
        rd, rs1, rs2 = parts[1:4]
        return Instruction(idx, instr_text, op, rd, rs1, rs2, "ALU")

    # Immediate ops: addi rd rs1 imm
    if op in ["addi"]:
        rd, rs1 = parts[1:3]
        return Instruction(idx, instr_text, op, rd, rs1, None, "ALU_IMMEDIATE")

    # Load: lw rd offset(rs1)
    if op == "lw":
        rd = parts[1]
        offset, reg = parts[2].split("(")
        rs1 = reg[:-1]  # remove ')'
        return Instruction(idx, instr_text, op, rd, rs1, None, "LOAD", int(offset))

    # Store: sw rs2 offset(rs1)
    if op == "sw":
        rs2 = parts[1]
        offset, reg = parts[2].split("(")
        rs1 = reg[:-1]
        return Instruction(idx, instr_text, op, None, rs1, rs2, "STORE", int(offset))

    raise ValueError(f"Unsupported instruction: {instr_text}")


def memory_may_overlap(i, j):
    """Conservatively check overlap for four-byte lw/sw accesses."""
    base_i = (i.rs1, i.producers.get(i.rs1))
    base_j = (j.rs1, j.producers.get(j.rs1))

    # Different or differently produced bases can still hold
    # addresses that overlap. Their relationship is unknown.
    if base_i != base_j:
        return True

    # Same base value: compare four-byte address ranges.
    # Assumes these address calculations do not wrap around.
    return abs(i.offset - j.offset) < 4


def build_dependency_dag(instructions):
    """
    Build a DAG where edges represent dependencies:
    - RAW (read after write)
    - WAR (write after read)
    - WAW (write after write)
    Returns adjacency list: graph[i] = set of nodes that depend on i.
    """
    graph = {i.idx: set() for i in instructions}

    for i in instructions:
        for j in instructions:
            if i.idx >= j.idx:
                continue  # only forward dependencies

            # RAW: j reads something i writes
            if i.writes() & j.reads():
                graph[i.idx].add(j.idx)

            # WAR: j writes something i reads
            if i.reads() & j.writes():
                graph[i.idx].add(j.idx)

            # WAW: both write same register
            if i.writes() & j.writes():
                graph[i.idx].add(j.idx)

            # Memory ordering: preserve order if either access is a store.
            if (i.instr_type in {"LOAD", "STORE"} and
                    j.instr_type in {"LOAD", "STORE"} and
                    (i.instr_type == "STORE" or j.instr_type == "STORE") and
                    memory_may_overlap(i, j)):
                graph[i.idx].add(j.idx)

    return graph


class RiscvScheduler:

    def __init__(self, block):
        self.instrs = [parse_riscv(text, idx) for idx, text in enumerate(block)]

        latest_writer = {}

        for instr in self.instrs:
            for reg in instr.reads():
                instr.producers[reg] = latest_writer.get(reg)

            # Update after reads to handle addi x1, x1, 1 correctly.
            for reg in instr.writes():
                latest_writer[reg] = instr.idx

        self.dag = build_dependency_dag(self.instrs)

    def goal_test(self, state):
        return len(state) == len(self.dag)

    def pipeline_diagram(self, schedule):
        """Return a five-stage pipeline diagram with load-use stalls."""
        schedule = tuple(schedule)

        if not schedule:
            return "Empty schedule."

        rows = []
        previous_id = None
        previous_ex = None

        for position, instr_idx in enumerate(schedule):
            if position == 0:
                fetch = 1
                decode = 2
            else:
                # Fetch follows the previous instruction's initial decode.
                # Decode waits until the previous instruction enters EX.
                fetch = previous_id
                decode = previous_ex

            stall = (position > 0 and self.needs_stall(schedule[position - 1], instr_idx))

            execute = decode + 1 + int(stall)

            stages = {
                fetch: "IF",
                decode: "ID",
                execute: "EX",
                execute + 1: "MEM",
                execute + 2: "WB",
            }

            # Instruction held in IF while the preceding instruction stalls.
            for cycle in range(fetch + 1, decode):
                stages[cycle] = "ST"

            # Instruction held in ID by its own load-use dependency.
            for cycle in range(decode + 1, execute):
                stages[cycle] = "ST"

            rows.append((instr_idx, stages))
            previous_id = decode
            previous_ex = execute

        total_cycles = previous_ex + 2

        header = ["Instruction"] + [str(cycle) for cycle in range(1, total_cycles + 1)]
        lines = ["| " + " | ".join(header) +
                 " |", "| " + " | ".join(["---"] * len(header)) + " |", ]

        for instr_idx, stages in rows:
            text = self.instrs[instr_idx].text
            cells = [f"[{instr_idx}] {text}"] + [
                stages.get(cycle, "")
                for cycle in range(1, total_cycles + 1)
            ]

            lines.append("| " + " | ".join(cells) + " |")

        lines.append(f"\nCycles: {total_cycles}; "            f"stalls: {self.count_stalls(schedule)}")

        return "\n".join(lines)

    def find_forwarding(self, schedule):
        """Return forwarding transfers using precomputed operand producers."""
        schedule = tuple(schedule)
        transfers = []
        ex_cycles = {}
        previous_ex = None

        for position, idx in enumerate(schedule):
            instr = self.instrs[idx]

            # Determine EX timing, including load-use stalls.
            if position == 0:
                execute = 3
            else:
                stall = self.needs_stall(schedule[position - 1], idx)
                execute = previous_ex + 1 + int(stall)

            final_id = execute - 1

            # Stores consume their address in EX and their data in MEM.
            operands = []

            if instr.rs1 is not None:
                role = "address" if instr.op == "sw" else "source"
                operands.append((instr.rs1, role))

            if instr.rs2 is not None:
                role = "store data" if instr.op == "sw" else "source"
                operands.append((instr.rs2, role))

            for reg, role in operands:
                producer_idx = instr.producers.get(reg)

                if reg == "x0" or producer_idx is None:
                    continue

                if producer_idx not in ex_cycles:
                    raise ValueError(
                        f"Instruction {idx} scheduled before "
                        f"its producer {producer_idx}"
                    )

                producer = self.instrs[producer_idx]
                producer_ex = ex_cycles[producer_idx]
                producer_wb = producer_ex + 2

                # Assumes WB writes before register reads in final ID.
                if producer_wb <= final_id:
                    continue

                destination_stage = "EX"
                destination_cycle = execute

                # An adjacent load supplies store data directly to MEM.
                if role == "store data" and producer.op == "lw" and producer_ex + 1 == execute:
                    destination_stage = "MEM"
                    destination_cycle = execute + 1

                if destination_cycle == producer_ex + 1:
                    source_stage = "EX/MEM"
                elif destination_cycle == producer_wb:
                    source_stage = "MEM/WB"
                else:
                    raise ValueError(
                        f"Unsupported forwarding timing: "
                        f"instruction {producer_idx} to {idx}"
                    )

                transfers.append({
                    "producer": producer_idx,
                    "consumer": idx,
                    "register": reg,
                    "role": role,
                    "source": source_stage,
                    "destination": destination_stage,
                    "cycle": destination_cycle,
                })

            ex_cycles[idx] = execute
            previous_ex = execute

        return transfers

    def count_stalls(self, schedule):
        return sum(self.needs_stall(curr, nxt) for curr, nxt in zip(schedule, schedule[1:]))

    def needs_stall(self, curr_idx, nxt_idx):
        """Return whether an adjacent pair requires a load-use stall."""
        curr = self.instrs[curr_idx]
        nxt = self.instrs[nxt_idx]

        if curr.instr_type != "LOAD" or curr.rd == "x0":
            return False

        if nxt.instr_type == "STORE":
            return curr.rd == nxt.rs1

        return curr.rd in nxt.reads()

    def schedule_cost(self, schedule):
        """Return cycles for a five-stage pipeline with forwarding."""
        if not schedule:
            return 0

        return len(schedule) + 4 + self.count_stalls(schedule)

    def successors(self, state):
        """
        Given:
            state = tuple of scheduled instruction indices

        Yields:
            (new_state, instr) for each legal next instruction.
        """
        scheduled = set(state)
        remaining = set(self.dag) - scheduled

        for instr in remaining:
            preds = {
                i for i, vals in self.dag.items()
                if instr in vals
            }

            # All predecessors must already be scheduled
            if preds.issubset(scheduled):
                new_state = state + (instr,)
                yield new_state, instr


    def ucs(self, max_expansions=2000000):
        start = ()
        frontier = []  # [(0, start, [])]  # (cost, state, path)
        visited = {}  # best cost seen for each state
        num_expanded_states = 0

        heapq.heappush(frontier, (num_expanded_states, start, []))

        while frontier:
            cost, state, path = heapq.heappop(frontier)

            # Skip if we have already seen a cheaper version of this state
            if state in visited and visited[state] <= cost:
                continue

            visited[state] = cost

            num_expanded_states += 1

            if self.goal_test(state):
                return path, cost, num_expanded_states, "goal"

            if num_expanded_states >= max_expansions:
                return None, math.inf, num_expanded_states, "fail2"

            # Expand successors
            for new_state, instr in self.successors(state):
                new_cost = self.schedule_cost(new_state)
                new_path = path + [instr]
                heapq.heappush(frontier, (new_cost, new_state, new_path))

        return None, math.inf, num_expanded_states, "fail1"

    def heuristic(self, state):
        """Lower bound: one cycle per remaining instruction."""
        return len(self.instrs) - len(state)

    def astar_search(self, max_expansions=2000000):
        """Return the schedule, cost, expanded states, and status."""
        start_state = ()
        num_expanded_states = 0
        visited = set()
        counter = itertools.count()

        # Entries: (f, g, tie-breaker, partial schedule)
        pq = [(self.heuristic(start_state), 0, next(counter), start_state,)]

        best_cost = {start_state: 0}

        while pq:
            f, g, _, state = heapq.heappop(pq)

            if state in visited:
                continue

            num_expanded_states += 1

            if self.goal_test(state):
                return list(state), g, num_expanded_states, "goal"

            if num_expanded_states >= max_expansions:
                return None, math.inf, num_expanded_states, "fail2"

            visited.add(state)

            for new_state, instr in self.successors(state):
                new_g = self.schedule_cost(new_state)

                if new_state not in best_cost or new_g < best_cost[new_state]:
                    best_cost[new_state] = new_g
                    new_f = new_g + self.heuristic(new_state)

                    heapq.heappush(pq, (new_f, new_g, next(counter), new_state,))

        return None, math.inf, num_expanded_states, "fail1"
