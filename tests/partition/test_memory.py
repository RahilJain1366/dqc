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


def test_state_teleport_costs_one_ebit_per_hop(tmp_path):
    network = NetworkGraph(_network_path(tmp_path, 3, 2, "chain", 1))
    a, b, c = network.qpu_ids()
    assert network.state_teleport_ebit_cost(a, a) == 0
    assert network.state_teleport_ebit_cost(a, b) == 1
    assert network.state_teleport_ebit_cost(a, c) == 2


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
