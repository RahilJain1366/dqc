"""Tests for memory qubits and one-way state teleportation."""

import json

import pytest

from memq_dqc import Compiler
from memq_dqc.assets import circuit_path
from memq_dqc.builder.extract_utils import (
    MoveOp,
    SwapOp,
    _synthesize_boundary_ops,
)
from memq_dqc.network import NetworkGraph, generate_network
from memq_dqc.partition import QPU
from memq_dqc.partition.interaction.interaction import (
    _repair_active_overflow,
)
from memq_dqc.partition.partitioner import _resolve_memory_budget


def _network_path(tmp_path, qpus, comp, arrangement, memory):
    path = tmp_path / f"net_{memory}.json"
    path.write_text(
        json.dumps(
            generate_network(
                qpus, comp, arrangement, memory_qubits_per_qpu=memory
            )
        )
    )
    return str(path)


def _count(qasm: str, gate: str) -> int:
    return sum(
        line.strip().startswith(gate + " ") for line in qasm.splitlines()
    )


A, B = QPU(id=0), QPU(id=1)


def test_boundary_moves_one_way_when_destination_has_room():
    schedule = [{A: {0, 1}, B: {2}}, {A: {0}, B: {1, 2}}]
    assert _synthesize_boundary_ops(schedule, {0: 2, 1: 2}) == [
        [MoveOp(q=1, from_qpu=0, to_qpu=1)]
    ]


def test_boundary_swaps_when_destination_is_full():
    schedule = [{A: {0}, B: {1}}, {A: {1}, B: {0}}]
    (ops,) = _synthesize_boundary_ops(schedule, {0: 1, 1: 1})
    assert len(ops) == 1 and isinstance(ops[0], SwapOp)
    assert {ops[0].q0, ops[0].q1} == {0, 1}


def test_boundary_rejects_storage_overflow():
    with pytest.raises(ValueError, match="storage capacity"):
        _synthesize_boundary_ops([{A: {0, 1}, B: set()}], {0: 1, 1: 1})


def test_resolve_memory_budget(tmp_path):
    network = NetworkGraph(_network_path(tmp_path, 2, 2, "chain", 2))
    assert _resolve_memory_budget(network, None) == [2, 2]
    assert _resolve_memory_budget(network, 1) == [1, 1]
    assert _resolve_memory_budget(network, [0, 2]) == [0, 2]
    for bad in (3, -1, [1]):
        with pytest.raises(ValueError, match="memory_budget"):
            _resolve_memory_budget(network, bad)


def test_repair_moves_active_qubit_to_spare_comp_slot():
    repaired = _repair_active_overflow(
        [{0, 1, 2}, {3}], {0, 1, 2}, comp_sizes=[2, 2], storage_sizes=[3, 3]
    )
    assert repaired == [{1, 2}, {0, 3}]


def test_repair_sends_idle_qubit_back_when_storage_is_full():
    repaired = _repair_active_overflow(
        [{0, 1, 2}, {3, 4}], {0, 1, 2}, comp_sizes=[2, 2], storage_sizes=[3, 2]
    )
    assert repaired == [{1, 2, 3}, {0, 4}]


def test_state_teleport_costs_one_ebit_per_hop(tmp_path):
    network = NetworkGraph(_network_path(tmp_path, 3, 2, "chain", 1))
    a, b, c = network.qpu_ids()
    assert network.state_teleport_ebit_cost(a, a) == 0
    assert network.state_teleport_ebit_cost(a, b) == 1
    assert network.state_teleport_ebit_cost(a, c) == 2


def test_compile_with_memory_emits_teleport_and_verifies(tmp_path):
    compiler = Compiler(
        circuit_path("qft_n5"), _network_path(tmp_path, 3, 2, "chain", 1)
    )
    compiler.compile(memory_budget=1)
    assert _count(compiler.distributed_qasm, "teleport") >= 1
    assert compiler.verify()


def test_zero_memory_budget_matches_network_without_memory(tmp_path):
    plain = Compiler(
        circuit_path("qft_n5"), _network_path(tmp_path, 3, 2, "chain", 0)
    )
    plain.compile()
    unused = Compiler(
        circuit_path("qft_n5"), _network_path(tmp_path, 3, 2, "chain", 1)
    )
    unused.compile(memory_budget=0)
    assert unused.cost == plain.cost
    assert _count(unused.distributed_qasm, "teleport") == 0
    assert _count(unused.distributed_qasm, "rswap") == _count(
        plain.distributed_qasm, "rswap"
    )


def test_memory_does_not_raise_cost_over_greedy_one_way_moves(tmp_path):
    # qft_n10 on a 2x5 chain: greedy one-way moves alone cost 32 > 31.
    costs = []
    for memory in (0, 1):
        compiler = Compiler(
            circuit_path("qft_n10"),
            _network_path(tmp_path, 2, 5, "chain", memory),
        )
        compiler.compile()
        costs.append(compiler.cost)
    assert costs[1] <= costs[0]


@pytest.fixture(scope="module")
def adder_with_memory(tmp_path_factory):
    path = _network_path(tmp_path_factory.mktemp("net"), 4, 7, "ring", 2)
    compiler = Compiler(circuit_path("adder_n28"), path)
    compiler.compile()
    return compiler


def test_memory_usage_report(adder_with_memory):
    compiler = adder_with_memory
    usage = compiler.memory_usage
    qpus = compiler.network.qpu_ids()
    assert len(usage) == len(compiler.partitioner.windows)
    assert all(set(window) == set(qpus) for window in usage)
    assert all(0 <= n <= 2 for window in usage for n in window.values())
    peak = compiler.peak_memory_per_qpu
    assert peak == {q: max(window[q] for window in usage) for q in qpus}
    assert any(peak.values())


def test_memory_usage_is_zero_without_memory(tmp_path):
    compiler = Compiler(
        circuit_path("qft_n5"), _network_path(tmp_path, 3, 2, "chain", 0)
    )
    compiler.compile()
    assert compiler.memory_usage
    assert not any(n for w in compiler.memory_usage for n in w.values())
    assert set(compiler.peak_memory_per_qpu.values()) == {0}


def test_injected_placement_with_uneven_counts_is_accepted(adder_with_memory):
    compiler = adder_with_memory
    schedule = compiler.partitioner.schedule
    assert len({tuple(sorted(map(len, w.values()))) for w in schedule}) > 1
    assert compiler.recompile_with_placement(schedule).operations


def _move(window, qubits, dst):
    moved = {qpu: set(qs) - set(qubits) for qpu, qs in window.items()}
    target = next(qpu for qpu in moved if qpu.id == dst)
    moved[target] |= set(qubits)
    return moved


def test_injected_placement_rejects_memory_overflow(adder_with_memory):
    compiler = adder_with_memory
    schedule = list(compiler.partitioner.schedule)
    others = sorted(
        q for qpu, qs in schedule[0].items() if qpu.id != 0 for q in qs
    )
    schedule[0] = _move(schedule[0], others[:3], 0)  # 10 > 7 comp + 2 memory
    with pytest.raises(ValueError, match="memory"):
        compiler.recompile_with_placement(schedule)


def test_injected_placement_rejects_too_many_acting_qubits(adder_with_memory):
    compiler = adder_with_memory
    schedule = list(compiler.partitioner.schedule)
    windows = compiler.partitioner.windows
    idx, window = next(
        (i, w)
        for i, w in enumerate(schedule)
        if max(map(len, w.values())) <= 7
    )
    active = {q for op in windows[idx] for q in op.qubit_indices}
    qpu0 = next(qpu for qpu in window if qpu.id == 0)
    room = 9 - len(window[qpu0])
    incoming = sorted(q for q in active - window[qpu0])[:room]
    if len(window[qpu0] & active) + len(incoming) <= 7:
        pytest.skip("not enough active qubits to overflow computation slots")
    schedule[idx] = _move(window, incoming, 0)
    with pytest.raises(ValueError, match="acted on"):
        compiler.recompile_with_placement(schedule)


def test_move_crosses_several_full_qpus(tmp_path):
    from memq_dqc.circuit.dag.distributed import _MemoryLayout

    network = NetworkGraph(_network_path(tmp_path, 4, 1, "chain", 0))
    # One slot per QPU: QPUs 1 and 2 are full, QPU 3 is empty.
    layout = _MemoryLayout(
        placement={0: (0, 0), 1: (1, 0), 2: (2, 0)},
        comp=dict.fromkeys(range(4), 1),
        storage=dict.fromkeys(range(4), 1),
        network=network,
    )
    statements = layout.move(0, 3)

    assert [s.name for s in statements] == [
        "rswap",
        "rswap",
        "teleport",
        "teleport",
        "teleport",
    ]
    assert layout.placement == {0: (3, 0), 1: (1, 0), 2: (2, 0)}
    # Replay the ops as slot swaps (what verify does) and compare.
    held = {pos: q for q, pos in {0: (0, 0), 1: (1, 0), 2: (2, 0)}.items()}
    for statement in statements:
        a, b = (
            (int(qubit.register_name[1:]), qubit.index)
            for qubit in statement.qubits[:2]
        )
        held[a], held[b] = held.get(b), held.get(a)
    assert {q: pos for pos, q in held.items() if q is not None} == (
        layout.placement
    )


def test_memory_never_costs_more_than_no_memory(tmp_path):
    # Used to fail to compile (two full QPUs in a row) and to cost more.
    costs = []
    for memory in (0, 1):
        compiler = Compiler(
            circuit_path("qft_n18"),
            _network_path(tmp_path, 4, 5, "chain", memory),
        )
        compiler.compile()
        costs.append(compiler.cost)
    assert costs[1] <= costs[0]


def test_fingerprint_separates_memory_budgets(tmp_path):
    from memq_dqc import (
        compile_scheduling_instance,
        compute_scheduling_source_fingerprint,
    )
    from memq_dqc.scheduler.instance import SchedulingCompileOptions

    network = _network_path(tmp_path, 3, 2, "chain", 1)
    circuit = circuit_path("qft_n5")
    all_memory = SchedulingCompileOptions()  # None: every memory qubit
    no_memory = SchedulingCompileOptions(memory_budget=(0, 0, 0))
    keys = [
        compute_scheduling_source_fingerprint(circuit, network, options)
        for options in (all_memory, no_memory)
    ]
    assert keys[0] != keys[1]
    # The precomputed key is the one the compiled instance records.
    for key, options in zip(keys, (all_memory, no_memory), strict=True):
        instance = compile_scheduling_instance(
            circuit, network, options=options
        )
        assert instance.source_fingerprint == key


def test_animation_accepts_a_schedule_that_uses_memory(adder_with_memory):
    import matplotlib

    matplotlib.use("Agg")
    from memq_dqc import Scheduler
    from memq_dqc.visualization import animate_circuit_execution

    scheduler = Scheduler(adder_with_memory)
    scheduler.run()
    used = {q for op in scheduler.schedule.operations for q in op.qubits}
    assert "q0[7]" in used  # a memory slot
    animation = animate_circuit_execution(
        adder_with_memory.network, scheduler.schedule
    )
    assert animation is not None
