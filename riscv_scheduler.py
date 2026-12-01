import heapq
import itertools
import math
import re

REGISTER_ALIASES = {
    "zero": "x0", "ra": "x1", "sp": "x2", "gp": "x3", "tp": "x4", "t0": "x5", "t1": "x6", "t2": "x7", "s0": "x8",
    "fp": "x8", "s1": "x9", "a0": "x10", "a1": "x11", "a2": "x12", "a3": "x13", "a4": "x14", "a5": "x15", "a6": "x16",
    "a7": "x17", "s2": "x18", "s3": "x19", "s4": "x20", "s5": "x21", "s6": "x22", "s7": "x23", "s8": "x24", "s9": "x25",
    "s10": "x26", "s11": "x27", "t3": "x28", "t4": "x29", "t5": "x30", "t6": "x31",
}


def normalize_register(reg):
    reg = reg.strip().lower()
    reg = REGISTER_ALIASES.get(reg, reg)

    if not re.fullmatch(r"x(?:[0-9]|[12][0-9]|3[01])", reg):
        raise ValueError(f"Invalid RISC-V register: {reg}")

    return reg


class Instruction:
    def __init__(self, idx, text, op, rd, rs1, rs2, instr_type=None, offset=None):
        self.idx = idx  # instruction index in the block
        self.text = text  # canonical assembly text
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


# Supported RV64 register and instruction syntax.
REG_TOKEN = r"[a-z][a-z0-9]*|x[0-9]+"
ALU_PATTERN = re.compile(rf"^(add|sub|and|or|xor)\s+({REG_TOKEN})\s*,\s*({REG_TOKEN})\s*,\s*({REG_TOKEN})$", re.I)
IMM_PATTERN = re.compile(rf"^(addi|slli)\s+({REG_TOKEN})\s*,\s*({REG_TOKEN})\s*,\s*([+-]?\d+)$", re.I)
MEM_PATTERN = re.compile(rf"^(lw|sw)\s+({REG_TOKEN})\s*,\s*([+-]?\d+)\s*\(\s*({REG_TOKEN})\s*\)$", re.I)


def parse_riscv(instr_text, idx):
    """Decode a supported RV64 instruction and canonicalize register names.

    Keeps the existing Instruction API, including instr_type and offset.
    The normalized .text can be emitted directly as RISC-V assembly.
    """
    text = instr_text.split("#", 1)[0].strip().lower()
    if not text:
        raise ValueError(f"Empty instruction at index {idx}")

    match = ALU_PATTERN.fullmatch(text)
    if match:
        op, rd, rs1, rs2 = match.groups()
        rd, rs1, rs2 = map(normalize_register, (rd, rs1, rs2))
        canonical = f"{op} {rd}, {rs1}, {rs2}"
        return Instruction(idx, canonical, op, rd, rs1, rs2, "ALU")

    match = IMM_PATTERN.fullmatch(text)
    if match:
        op, rd, rs1, immediate = match.groups()
        rd, rs1 = map(normalize_register, (rd, rs1))
        immediate = int(immediate)
        if op == "addi" and not -2048 <= immediate <= 2047:
            raise ValueError(f"addi immediate out of range: {immediate}")
        if op == "slli" and not 0 <= immediate <= 63:
            raise ValueError(f"slli shift amount out of range: {immediate}")
        canonical = f"{op} {rd}, {rs1}, {immediate}"
        return Instruction(idx, canonical, op, rd, rs1, None, "ALU_IMMEDIATE")

    match = MEM_PATTERN.fullmatch(text)
    if match:
        op, data_reg, offset, base_reg = match.groups()
        data_reg = normalize_register(data_reg)
        base_reg = normalize_register(base_reg)
        offset = int(offset)
        if not -2048 <= offset <= 2047:
            raise ValueError(f"{op} offset out of range: {offset}")
        canonical = f"{op} {data_reg}, {offset}({base_reg})"
        if op == "lw":
            return Instruction(idx, canonical, op, data_reg, base_reg, None, "LOAD", offset)
        return Instruction(idx, canonical, op, None, base_reg, data_reg, "STORE", offset)

    raise ValueError(f"Unsupported or malformed RISC-V instruction: {instr_text}")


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

    def pipeline_rows(self, schedule):
        """Return a five-stage pipeline diagram with load-use stalls."""

        if not schedule:
            return 0, []

        rows = []

        previous_id = None
        previous_ex = None

        for position, instr_idx in enumerate(schedule):

            # First instruction starts at cycle 1.
            if position == 0:
                fetch = 1
                decode = 2
                stall = False

            else:
                # Next instruction follows the previous instruction.
                fetch, decode = previous_id, previous_ex

                # Check for a load-use dependency.
                stall = self.needs_stall(schedule[position - 1], instr_idx)

            # Determine execution cycle.
            execute = decode + 1

            if stall:
                execute += 1

            # Build the normal pipeline stages.
            stages = {
                fetch: "IF",
                decode: "ID",
                execute: "EX",
                execute + 1: "MEM",
                execute + 2: "WB",
            }

            # Insert waiting cycles between IF and ID.
            for cycle in range(fetch + 1, decode):
                stages[cycle] = "ST"

            # Insert waiting cycles between ID and EX.
            if stall:
                stages[decode + 1] = "ST"

            rows.append((instr_idx, stages))

            # Save stage positions for the next instruction.
            previous_id = decode
            previous_ex = execute

        total_cycles = previous_ex + 2

        return total_cycles, rows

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

    def forced_stall_heuristic(self, state):

        h = self.heuristic(state)

        # Initial or terminal state
        if not state or h == 0:
            return h

        last = state[-1]

        # Only loads can introduce stalls in our pipeline model
        if self.instrs[last].instr_type != "LOAD":
            return h

        # Check for a stall-free ready instruction
        for _, j in self.successors(state):
            if not self.needs_stall(last, j):
                return h

        # All ready instructions introduce a stall
        return h + 1

    def astar_search(self, max_expansions=2000000, use_forced_stall=False):
        """Return the schedule, cost, expanded states, and status."""

        start_state = ()
        num_expanded_states = 0
        visited = set()
        counter = itertools.count()

        # Select heuristic
        select_heuristic = (self.forced_stall_heuristic if use_forced_stall else self.heuristic)

        # Entries: (f, g, tie-breaker, partial schedule)
        pq = [(select_heuristic(start_state), 0, next(counter), start_state)]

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
                    new_f = new_g + select_heuristic(new_state)

                    heapq.heappush(
                        pq, (new_f, new_g, next(counter), new_state)
                    )

        return None, math.inf, num_expanded_states, "fail1"
