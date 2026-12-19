"""Portal Neuron 0 local-gossip supervisory priority biasing (hotspot injection & task queue ranking)."""

from __future__ import annotations

from neuromesh.core.mesh_plasticity import MeshNetwork
from neuromesh.core.types import PacketType, TargetSighting, Task, TaskType


class PortalNeuromodulator:
    """Manages operator-injected supervisory priority biases strictly at Portal Neuron 0.

    Propagates updates hop-by-hop via local gossip across active RF links only.
    """

    def __init__(self, mesh: MeshNetwork, portal_id: str = "portal") -> None:
        self.mesh = mesh
        self.portal_id = portal_id
        self.tasks: dict[str, Task] = {}
        self.task_order: list[str] = []
        self._next_hotspot_id = 1

    def inject_explore_hotspot(
        self,
        x: float,
        y: float,
        timestamp_s: float,
        current: float = 2.5,
    ) -> Task:
        """Create an OPERATOR_HOTSPOT task at Neuron 0 with excitatory bias I_ext=+2.5.

        Propagates hop-by-hop over active RF links ONLY. Disconnected clusters do NOT
        receive this hotspot until a relay or mule reconnects.
        """
        tid = f"HOTSPOT_{self._next_hotspot_id:02d}"
        self._next_hotspot_id += 1
        task = Task(
            task_id=tid,
            task_type=TaskType.OPERATOR_HOTSPOT,
            x=float(x),
            y=float(y),
            priority_bias=2.0,
            operator_current=float(current),
            created_at=float(timestamp_s),
            source="operator",
        )
        self.tasks[tid] = task
        self.task_order.insert(0, tid)
        self.mesh.node_known_tasks.setdefault(self.portal_id, {})[tid] = task

        pkt = self.mesh.new_packet(
            packet_type=PacketType.OPERATOR_HOTSPOT,
            src_id=self.portal_id,
            dst_id=None,
            timestamp_s=timestamp_s,
            ttl=16,
            payload={"task": task},
        )
        self.mesh.enqueue_packet(pkt)
        return task

    def reorder_tasks(self, ordered_task_ids: list[str], timestamp_s: float) -> dict[str, float]:
        """Assign normalized rank biases b_rank in [-1.0, +2.0] and emit hop-by-hop update."""
        valid = [tid for tid in ordered_task_ids if tid in self.tasks]
        # Keep any omitted tasks appended at the end preserving prior relative order
        for tid in self.task_order:
            if tid not in valid and tid in self.tasks:
                valid.append(tid)
        self.task_order = valid

        n = len(valid)
        biases: dict[str, float] = {}
        for rank, tid in enumerate(valid):
            if n == 1:
                bias = 2.0
            else:
                # rank 0 -> +2.0, rank n-1 -> -1.0
                bias = 2.0 - 3.0 * (rank / (n - 1))
            self.tasks[tid].priority_bias = float(bias)
            biases[tid] = float(bias)

        if biases:
            pkt = self.mesh.new_packet(
                packet_type=PacketType.TASK_PRIORITY,
                src_id=self.portal_id,
                dst_id=None,
                timestamp_s=timestamp_s,
                ttl=16,
                payload={"priority_biases": biases},
            )
            self.mesh.enqueue_packet(pkt)
        return biases

    def sync_from_portal_casualties(
        self,
        portal_casualties: dict[str, TargetSighting],
        timestamp_s: float,
    ) -> None:
        """Populate VERIFY_CASUALTY queue items for casualties confirmed at Portal Neuron 0."""
        for cid, sighting in portal_casualties.items():
            tid = f"VERIFY_{cid}"
            if tid not in self.tasks:
                task = Task(
                    task_id=tid,
                    task_type=TaskType.VERIFY_CASUALTY,
                    x=sighting.x,
                    y=sighting.y,
                    priority_bias=1.0,
                    operator_current=0.5,
                    created_at=timestamp_s,
                    source="portal_gossip",
                )
                self.tasks[tid] = task
                self.task_order.append(tid)

    def get_task_queue(self) -> list[Task]:
        """Return portal-known tasks in current operator priority order."""
        return [self.tasks[tid] for tid in self.task_order if tid in self.tasks]
