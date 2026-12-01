

from __future__ import annotations

from typing import Sequence

from alns import ALNSConfig, ALNSResult, ContainerType, PackingItem, SingleStageALNS, Topology


class ProposedALNS(SingleStageALNS):
    """Joint-objective ALNS initialized by container-fit regular blocks."""

    def build_initial_solution(self) -> Topology:
        # Lazy import keeps the regular-block dependency explicit.
        from regular_blocks import build_units

        topology = Topology()
        for unit in build_units(self.items, self.container_types, "container_fit"):
            self._insert_best_unit(topology, unit)
        self._assert_complete(topology)
        return topology


def solve_proposed(
    items: Sequence[PackingItem],
    container_types: Sequence[ContainerType],
    config: ALNSConfig | None = None,
) -> ALNSResult:
    """Run only the proposed method and return its native ALNS result."""
    return ProposedALNS(items, container_types, config).solve()
