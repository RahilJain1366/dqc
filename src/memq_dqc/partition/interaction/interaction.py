# Copyright 2026 memQ Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Interaction partitioning implementation."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable

import networkx as nx
from openqasm3 import ast

# TODO: these imports should be as limited and repeatable as possible
from memq_dqc._logging import StepTimer
from memq_dqc.circuit.op import Op
from memq_dqc.network import NetworkGraph
from memq_dqc.network.network_graph import REMOTE_SWAP_EBIT_COST
from memq_dqc.partition.partitioner import QPU, BasePartitioner
from memq_dqc.partition.subroutines import kl_partition
from memq_dqc.partition.utils import partition_cost
from memq_dqc.preprocessing.qasm.analysis import count_total_qubits
from memq_dqc.utils.circuit_utils import (
    build_window_interaction_graph,
    create_initial_subcircuit_graph,
    get_windows,
    movement_cost,
)
from memq_dqc.utils.common import qubit_partition_map

logger = logging.getLogger(__name__)

# Historical default seed for the randomized initial KL partitioning, used when
# no explicit seed is provided so prior behavior is preserved bit-for-bit.
_DEFAULT_KL_SEED = 42


class InteractionPartitioner(BasePartitioner):
    """Partition qubits using the Interaction (TODO: cite) algorithm."""

    # TODO: both state teleportation AND remote gates must account for required rswaps to get there
    def __init__(
        self,
        network: NetworkGraph,
        program: ast.Program,
        *,
        window_length: int | None = None,
        seed: int | None = None,
    ) -> None:
        """Initialize the Interaction partitioner.

        Args:
            network: Network graph describing available resources.
            program: Parsed OpenQASM 3 program.
            window_length: Number of two-qubit gates per window.
            seed: Optional seed for the randomized initial partitioning. When
                omitted the historical default seed is used, preserving prior
                behavior.
        """
        super().__init__(network, program, seed=seed)
        self.window_length = window_length
        self.one_way_moves = True
        """Whether memory mode also tries greedy one-way qubit moves."""

    def run(self) -> None:
        """Run the Interaction partitioning algorithm.

        Updates:
            cost, schedule, and windows with the latest partitioning results.
        """
        overall_timer = StepTimer()
        num_qubits = count_total_qubits(self.circuit.mono.program)
        partition_sizes = _effective_partition_sizes(
            self.network.comp_qubits_per_qpu(),
            num_qubits,
        )
        circuit = self.circuit
        num_two_qubit_ops = circuit.mono.num_two_qubit_gates
        window_length_mode = "provided"
        # Determining optimal window size
        if self.window_length is None:
            window_length_mode = "auto"
            if num_two_qubit_ops == 0:
                self.window_length = 1
            else:
                # Default segment length: 2*sqrt(g), bounded. The sqrt keeps
                # the segment count and the segment size growing at the same
                # rate as the circuit; the bounds keep a segment's interaction
                # graph large enough to be informative and small enough to keep
                # the per-segment KL pass inexpensive. This is a starting point,
                # not an optimum -- window_length is an explicit input and
                # is worth sweeping for a given circuit and network.
                base_window = 2.0 * math.sqrt(num_two_qubit_ops)
                min_window = 1 if num_two_qubit_ops < 10 else 10
                max_window = min(100, num_two_qubit_ops)
                self.window_length = max(
                    min_window, min(int(round(base_window)), max_window)
                )

        logger.debug(
            "Interaction partitioning parameters: logical_qubits=%d "
            "two_qubit_ops=%d window_length=%d mode=%s partition_sizes=%s.",
            num_qubits,
            num_two_qubit_ops,
            self.window_length,
            window_length_mode,
            partition_sizes,
        )

        windows_timer = StepTimer()
        windows = get_windows(circuit, self.window_length)
        if not windows:
            raise ValueError(
                "No operation windows generated from the circuit."
            )
        logger.debug(
            "Generated %d partition windows in %.3fs.",
            len(windows),
            windows_timer.elapsed_seconds(),
        )
        # QPU IDs must share the ordering of ``partition_sizes`` (both come
        # from the network's processor order) so a partition index maps to
        # the correct QPU when scoring crossing edges below.
        network_qpu_ids = self.network.qpu_ids()
        if len(network_qpu_ids) != len(partition_sizes):
            raise ValueError(
                "Network QPU count does not match partition count: "
                f"{len(network_qpu_ids)} QPUs vs "
                f"{len(partition_sizes)} partitions."
            )

        def _remote_ebit_multiplier(part_a: int, part_b: int) -> float:
            qpu_a = network_qpu_ids[part_a]
            qpu_b = network_qpu_ids[part_b]
            return float(self.network.remote_gate_ebit_cost(qpu_a, qpu_b))

        self.windows = windows
        qpus = [QPU(id=qpu_id) for qpu_id in network_qpu_ids]
        # With memory, a QPU may hold up to comp + budget qubits between
        # windows, but only qubits idle in a window may sit beyond comp.
        use_memory = any(self.memory_budget)
        comp_sizes = self.network.comp_qubits_per_qpu()
        storage_sizes = [
            comp + mem
            for comp, mem in zip(comp_sizes, self.memory_budget, strict=True)
        ]

        def _teleport_cost(part_a: int, part_b: int) -> float:
            return float(
                self.network.state_teleport_ebit_cost(
                    network_qpu_ids[part_a], network_qpu_ids[part_b]
                )
            )

        initial_partition_timer = StepTimer()
        initial_subcircuit = create_initial_subcircuit_graph(
            num_qubits, windows[0]
        )
        kl_seed = self.seed if self.seed is not None else _DEFAULT_KL_SEED
        partition_result = kl_partition(
            initial_subcircuit, partitions=partition_sizes, seed=kl_seed
        )

        total_entanglement_cost = partition_cost(
            initial_subcircuit,
            partition_result,
            edge_cost=_remote_ebit_multiplier,
        )
        logger.debug(
            "Initial partition computed in %.3fs with cost=%.3f.",
            initial_partition_timer.elapsed_seconds(),
            total_entanglement_cost,
        )
        window_partitions = [partition_result]

        follow_on_timer = StepTimer()
        for window_idx, ops in enumerate(windows[1:], start=1):
            window_timer = StepTimer()
            previous_partition = window_partitions[-1]
            if use_memory:
                previous_partition = _repair_active_overflow(
                    previous_partition,
                    {q for op in ops for q in op.qubit_indices},
                    comp_sizes,
                    storage_sizes,
                )
            partition_map = qubit_partition_map(previous_partition)
            window_graph, active_qubits = build_window_interaction_graph(
                ops, partition_map
            )
            if not active_qubits:
                window_partitions.append(previous_partition)
                logger.debug(
                    "Window %d reused previous partition in %.3fs: "
                    "no active qubits.",
                    window_idx,
                    window_timer.elapsed_seconds(),
                )
                continue

            active_partition_sizes = [
                len(partition & active_qubits)
                for partition in previous_partition
            ]
            active_partition = kl_partition(
                window_graph,
                partitions=active_partition_sizes,
                seed=kl_seed,
            )
            candidate_partition = _merge_partitions_with_active(
                previous_partition, active_partition, active_qubits
            )

            previous_cost = partition_cost(
                window_graph,
                previous_partition,
                edge_cost=_remote_ebit_multiplier,
            )
            candidate_cost = partition_cost(
                window_graph,
                candidate_partition,
                edge_cost=_remote_ebit_multiplier,
            ) + movement_cost(
                candidate_partition,
                previous_partition,
                network=self.network,
                qpu_ids=network_qpu_ids,
            )
            if candidate_cost <= previous_cost:
                chosen_partition = candidate_partition
                total_entanglement_cost += candidate_cost
                decision = "accepted"
            else:
                chosen_partition = previous_partition
                total_entanglement_cost += previous_cost
                decision = "reused_previous"
            if use_memory and self.one_way_moves:
                chosen_partition, gain = _improve_with_one_way_moves(
                    chosen_partition,
                    previous_partition,
                    ops,
                    comp_sizes,
                    storage_sizes,
                    gate_cost=_remote_ebit_multiplier,
                    move_cost=_teleport_cost,
                )
                total_entanglement_cost -= gain
            window_partitions.append(chosen_partition)

            logger.debug(
                "Window %d processed in %.3fs: active_qubits=%d "
                "previous_cost=%.3f candidate_cost=%.3f decision=%s.",
                window_idx,
                window_timer.elapsed_seconds(),
                len(active_qubits),
                previous_cost,
                candidate_cost,
                decision,
            )

        logger.debug(
            "Processed %d follow-on windows in %.3fs.",
            max(0, len(windows) - 1),
            follow_on_timer.elapsed_seconds(),
        )

        self.cost = total_entanglement_cost
        schedule_timer = StepTimer()
        self.schedule = _build_schedule(window_partitions, qpus)
        logger.debug(
            "Built schedule with %d windows in %.3fs. Total cost=%.3f "
            "overall_runtime=%.3fs.",
            len(self.schedule),
            schedule_timer.elapsed_seconds(),
            total_entanglement_cost,
            overall_timer.elapsed_seconds(),
        )


def _effective_partition_sizes(
    qpu_comp_capacities: list[int],
    num_logical_qubits: int,
) -> list[int]:
    """Build partition sizes that fit logical qubits within QPU capacities.

    Args:
        qpu_comp_capacities: Available computation-qubit capacities per QPU.
        num_logical_qubits: Number of logical qubits in the input circuit.

    Returns:
        Effective partition sizes for logical-qubit partitioning.

    Raises:
        ValueError: If network capacity is insufficient for logical qubits.
    """
    total_capacity = sum(qpu_comp_capacities)
    if total_capacity < num_logical_qubits:
        raise ValueError(
            "Insufficient computation-qubit capacity in network: "
            f"required={num_logical_qubits}, available={total_capacity}."
        )
    if total_capacity == num_logical_qubits:
        return list(qpu_comp_capacities)

    effective_sizes = list(qpu_comp_capacities)
    excess = total_capacity - num_logical_qubits
    for idx in reversed(range(len(effective_sizes))):
        if excess == 0:
            break
        removable = min(effective_sizes[idx], excess)
        effective_sizes[idx] -= removable
        excess -= removable

    return effective_sizes


def _repair_active_overflow(
    partition: list[set[int]],
    window_qubits: set[int],
    comp_sizes: list[int],
    storage_sizes: list[int],
) -> list[set[int]]:
    """Move qubits so no QPU acts on more qubits than its comp slots.

    A QPU over its computation capacity for this window sends an acting
    qubit to a QPU with spare computation capacity. If that QPU's storage is
    then over capacity, one of its idle qubits goes back the other way.
    Always succeeds when the circuit fits in total computation capacity.
    """
    repaired = [set(part) for part in partition]
    while True:
        over = next(
            (
                idx
                for idx, part in enumerate(repaired)
                if len(part & window_qubits) > comp_sizes[idx]
            ),
            None,
        )
        if over is None:
            return repaired
        under = next(
            idx
            for idx, part in enumerate(repaired)
            if len(part & window_qubits) < comp_sizes[idx]
        )
        qubit = min(repaired[over] & window_qubits)
        repaired[over].remove(qubit)
        repaired[under].add(qubit)
        if len(repaired[under]) > storage_sizes[under]:
            idle = min(repaired[under] - window_qubits)
            repaired[under].remove(idle)
            repaired[over].add(idle)


def _improve_with_one_way_moves(
    partition: list[set[int]],
    previous_partition: list[set[int]],
    ops: list[Op],
    comp_sizes: list[int],
    storage_sizes: list[int],
    *,
    gate_cost: Callable[[int, int], float],
    move_cost: Callable[[int, int], float],
) -> tuple[list[set[int]], float]:
    """Greedily relocate single interacting qubits into spare storage.

    A move is taken when the window's remote-gate cost saved exceeds the
    one-way teleport cost from the qubit's previous QPU, and the destination
    has a spare computation slot for this window and spare storage. Gate
    costs are unbiased e-bit estimates: a remote ``swap`` costs two pairs.

    Returns:
        The improved partition and the total estimated e-bit saving.
    """
    window_qubits = {q for op in ops for q in op.qubit_indices}
    window_graph = nx.Graph()
    for op in ops:
        if not op.is_two_qubit:
            continue
        a, b = op.qubit_indices[:2]
        pairs = REMOTE_SWAP_EBIT_COST if op.name == "swap" else 1
        weight = window_graph.get_edge_data(a, b, {"weight": 0})["weight"]
        window_graph.add_edge(a, b, weight=weight + pairs)
    improved = [set(part) for part in partition]
    home = qubit_partition_map(previous_partition)
    total_gain = 0.0

    def placement_cost(qubit: int, part: int, where: dict[int, int]) -> float:
        gates = sum(
            data.get("weight", 1.0) * gate_cost(part, where[neighbor])
            for neighbor, data in window_graph[qubit].items()
            if where[neighbor] != part
        )
        return gates + (
            move_cost(home[qubit], part) if home[qubit] != part else 0.0
        )

    for _ in range(len(window_graph) * len(improved)):
        where = qubit_partition_map(improved)
        best: tuple[float, int, int] | None = None
        for qubit in sorted(window_graph.nodes):
            src = where[qubit]
            current = placement_cost(qubit, src, where)
            for dst in range(len(improved)):
                if (
                    dst == src
                    or len(improved[dst] & window_qubits) >= comp_sizes[dst]
                    or len(improved[dst]) >= storage_sizes[dst]
                ):
                    continue
                gain = current - placement_cost(qubit, dst, where)
                if gain > 0 and (best is None or gain > best[0]):
                    best = (gain, qubit, dst)
        if best is None:
            break
        gain, qubit, dst = best
        improved[where[qubit]].remove(qubit)
        improved[dst].add(qubit)
        total_gain += gain
    return improved, total_gain


def _merge_partitions_with_active(
    p_old: list[set[int]],
    p_new_active: list[set[int]],
    active_qubits: set[int],
) -> list[set[int]]:
    """Merge active-qubit partitions into the previous full partition."""
    p_new = [set(p) for p in p_old]
    for idx in range(len(p_new)):
        p_new[idx] -= active_qubits
    for idx, part in enumerate(p_new_active):
        p_new[idx].update(part)
    return p_new


def _build_schedule(
    partitions: list[list[set[int]]],
    qpus: list[QPU],
) -> list[dict[QPU, set[int]]]:
    """Convert partitions to a schedule keyed by QPU objects."""
    return [
        {qpu: set(part) for qpu, part in zip(qpus, partition, strict=True)}
        for partition in partitions
    ]
