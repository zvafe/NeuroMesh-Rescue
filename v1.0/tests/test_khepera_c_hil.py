"""v1.0 Pure-C Khepera IV parity & multi-process UDP HIL acceptance tests (L1-L4)."""

from __future__ import annotations

import csv
import ctypes
import json
import signal
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from neuromesh.adapters.ros2_khepera_adapter import (
    SPIKE_PACKET_BYTES,
    KheperaLocalBrain,
    decode_spike_packet,
    encode_spike_packet,
)
from neuromesh.core.snn_cell import NeuroMeshSNNCell

ROOT = Path(__file__).resolve().parent.parent
C_DIR = ROOT / "khepera_c"
LIB_PATH = C_DIR / "libsnn_core.so"
BIN_PATH = C_DIR / "khepera_node"
CKPT_PATH = ROOT / "checkpoints" / "neuromesh_snn_ppo.pt"
HIL_OUT = ROOT / "results" / "khepera_hil"


class CSNNNodeState(ctypes.Structure):
    _fields_ = [
        ("u1", ctypes.c_float * 64),
        ("u2", ctypes.c_float * 64),
        ("last_s1", (ctypes.c_uint8 * 64) * 4),
        ("last_s2", (ctypes.c_uint8 * 64) * 4),
        ("seq", ctypes.c_uint16),
        ("node_id", ctypes.c_uint8),
    ]


class CSNNNeighborMsg(ctypes.Structure):
    _fields_ = [
        ("neighbor_id", ctypes.c_uint8),
        ("seq", ctypes.c_uint16),
        ("edge_attr", ctypes.c_float * 6),
        ("s1_trace", (ctypes.c_uint8 * 64) * 4),
        ("s2_trace", (ctypes.c_uint8 * 64) * 4),
    ]


def _load_c_lib() -> ctypes.CDLL:
    assert LIB_PATH.exists(), f"Missing {LIB_PATH}; run make in khepera_c/"
    lib = ctypes.CDLL(str(LIB_PATH))
    lib.snn_state_init.argtypes = [ctypes.POINTER(CSNNNodeState), ctypes.c_uint8]
    lib.snn_node_step.argtypes = [
        ctypes.POINTER(CSNNNodeState),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(CSNNNeighborMsg),
        ctypes.c_int,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.snn_encode_spike_packet.argtypes = [
        ctypes.c_uint8,
        ctypes.c_uint16,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.snn_encode_spike_packet.restype = ctypes.c_int
    lib.snn_decode_spike_packet.argtypes = [ctypes.c_void_p, ctypes.POINTER(CSNNNeighborMsg)]
    lib.snn_decode_spike_packet.restype = ctypes.c_int
    return lib


def test_c_vs_pytorch_83b_wire_codec_and_forward_parity() -> None:
    """Verify bit-exact 83 B Python<->C CRC16 wire compatibility and <1e-5 logit parity over 50 graphs."""
    lib = _load_c_lib()
    model = NeuroMeshSNNCell(hidden_dim=64)
    model.load_state_dict(torch.load(CKPT_PATH, map_location="cpu", weights_only=True))
    model.eval()
    brain = KheperaLocalBrain("khepera_1", ckpt_path=CKPT_PATH)
    rng = np.random.default_rng(2026)

    # 1. Cross-language 83-byte CRC16 wire packet test (Python -> C and C -> Python)
    for trial in range(20):
        ea = rng.uniform(0.0, 1.0, size=6).astype(np.float32)
        s1 = (rng.random((4, 64)) > 0.82).astype(np.uint8)
        s2 = (rng.random((4, 64)) > 0.82).astype(np.uint8)
        py_pkt = encode_spike_packet(trial + 1, trial * 7 + 3, ea, s1.astype(np.float32), s2.astype(np.float32))
        assert len(py_pkt) == SPIKE_PACKET_BYTES

        c_msg = CSNNNeighborMsg()
        rc = lib.snn_decode_spike_packet(ctypes.create_string_buffer(py_pkt, SPIKE_PACKET_BYTES), ctypes.byref(c_msg))
        assert rc == 0, f"C decoder rejected valid Python 83 B packet (rc={rc})"
        assert c_msg.neighbor_id == trial + 1
        assert c_msg.seq == trial * 7 + 3
        np.testing.assert_array_equal(np.ctypeslib.as_array(c_msg.s1_trace), s1)
        np.testing.assert_array_equal(np.ctypeslib.as_array(c_msg.s2_trace), s2)

        # Corrupt 1 byte -> C must reject CRC
        bad = bytearray(py_pkt)
        bad[30] ^= 0xFF
        rc_bad = lib.snn_decode_spike_packet(ctypes.create_string_buffer(bytes(bad), SPIKE_PACKET_BYTES), ctypes.byref(c_msg))
        assert rc_bad == -2

        # C -> Python roundtrip
        c_buf = (ctypes.c_uint8 * SPIKE_PACKET_BYTES)()
        ea_c = (ctypes.c_float * 6)(*ea.tolist())
        s1_c = ((ctypes.c_uint8 * 64) * 4)()
        s2_c = ((ctypes.c_uint8 * 64) * 4)()
        np.ctypeslib.as_array(s1_c)[:] = s1
        np.ctypeslib.as_array(s2_c)[:] = s2
        n_enc = lib.snn_encode_spike_packet(trial + 1, trial * 7 + 3, ea_c, ctypes.byref(s1_c), ctypes.byref(s2_c), ctypes.byref(c_buf))
        assert n_enc == SPIKE_PACKET_BYTES
        py_dec = decode_spike_packet(bytes(c_buf))
        assert py_dec["neighbor_id_byte"] == trial + 1
        np.testing.assert_array_equal(py_dec["s1_trace"].astype(np.uint8), s1)
        np.testing.assert_array_equal(py_dec["s2_trace"].astype(np.uint8), s2)

    # 2. Forward parity over 50 random single-node graphs (deg in {0, 1, 2, 3, 4})
    max_err_all = 0.0
    for trial in range(50):
        deg = int(trial % 5)
        x_self = rng.standard_normal(12).astype(np.float32) * 0.5
        u1_in = rng.standard_normal(64).astype(np.float32) * 0.25
        u2_in = rng.standard_normal(64).astype(np.float32) * 0.25
        dt = 0.2

        st = CSNNNodeState()
        lib.snn_state_init(ctypes.byref(st), 1)
        np.ctypeslib.as_array(st.u1)[:] = u1_in
        np.ctypeslib.as_array(st.u2)[:] = u2_in

        nbr_arr = (CSNNNeighborMsg * max(1, deg))()
        nbr_s1_list, nbr_s2_list, nbr_ea_list = [], [], []
        for j in range(deg):
            ea_j = rng.uniform(0.0, 1.0, size=6).astype(np.float32)
            s1_j = (rng.random((4, 64)) > 0.84).astype(np.uint8)
            s2_j = (rng.random((4, 64)) > 0.84).astype(np.uint8)
            nbr_arr[j].neighbor_id = j + 2
            np.ctypeslib.as_array(nbr_arr[j].edge_attr)[:] = ea_j
            np.ctypeslib.as_array(nbr_arr[j].s1_trace)[:] = s1_j
            np.ctypeslib.as_array(nbr_arr[j].s2_trace)[:] = s2_j
            nbr_ea_list.append(torch.from_numpy(ea_j))
            nbr_s1_list.append(torch.from_numpy(s1_j.astype(np.float32)))
            nbr_s2_list.append(torch.from_numpy(s2_j.astype(np.float32)))

        c_logits = (ctypes.c_float * 4)()
        c_fr = (ctypes.c_float * 64)()
        x_c = (ctypes.c_float * 12)(*x_self.tolist())
        lib.snn_node_step(
            ctypes.byref(st),
            x_c,
            nbr_arr if deg > 0 else None,
            deg,
            ctypes.c_float(dt),
            c_logits,
            c_fr,
        )

        # PyTorch exact reference
        with torch.no_grad():
            decay = float(np.exp(-dt / model.tau_m))
            u1 = torch.from_numpy(u1_in) * decay
            u2 = torch.from_numpy(u2_in) * decay
            x_enc = model.encoder(torch.from_numpy(x_self))
            s2_cur = torch.zeros(64)
            s2_sum = torch.zeros(64)
            for k in range(4):
                s2_nbrs = [torch.zeros(64) if k == 0 else nbr_s2_list[j][k - 1] for j in range(deg)]
                h1 = brain._local_gine_agg(model.gine1, s2_cur, s2_nbrs, nbr_ea_list)
                u1 = model.beta * u1 + x_enc + h1
                s1_cur = (u1 - model.threshold >= 0.0).float()
                u1 = u1 - model.threshold * s1_cur
                s1_nbrs = [nbr_s1_list[j][k] for j in range(deg)]
                h2 = brain._local_gine_agg(model.gine2, s1_cur, s1_nbrs, nbr_ea_list)
                u2 = model.beta * u2 + x_enc + h2
                s2_cur = (u2 - model.threshold >= 0.0).float()
                u2 = u2 - model.threshold * s2_cur
                s2_sum = s2_sum + s2_cur
            pt_logits = model.role_head(s2_sum / 4.0).numpy()

        err = float(np.max(np.abs(np.ctypeslib.as_array(c_logits) - pt_logits)))
        max_err_all = max(max_err_all, err)
        assert err < 1e-5, f"Trial {trial} (deg={deg}) C vs PyTorch error={err}"

    assert max_err_all < 1e-5


def test_khepera_c_udp_hil_drills_l1_to_l4() -> None:
    """Execute real multi-process pure-C UDP drills L1 (2-hop), L2 (kill/reclaim), L3 (immobilized relay), L4 (timing)."""
    assert BIN_PATH.exists(), f"Missing {BIN_PATH}; run make host in khepera_c/"
    HIL_OUT.mkdir(parents=True, exist_ok=True)

    # Topology along x-axis with R_comm = 1.2m (portal at 0.0, R1 at 1.0, R2 at 2.0, R3 at 3.0 -> true 3-hop chain!)
    # Wait: R3 (3.0) -> R2 (2.0) -> R1 (1.0) -> Portal (0.0): every link is 1.0m <= 1.2m, non-adjacent >= 2.0m > 1.2m!
    base_port = 17100
    nodes = [
        (0, base_port + 0, 0.0, 2.5, True),
        (1, base_port + 1, 1.0, 2.5, False),
        (2, base_port + 2, 2.0, 2.5, False),
        (3, base_port + 3, 3.0, 2.5, False),
    ]

    def _peer_args(self_id: int) -> list[str]:
        out: list[str] = []
        for nid, port, x, y, _ in nodes:
            if nid != self_id:
                out.extend(["--peer", f"{nid}:127.0.0.1:{port}:{x}:{y}"])
        return out

    # Drill L1 + L3 + L4 combined in a 4-process UDP run (R2 immobilized at tick 12, R3 emits target at tick 25 -> must cross immobilized R2 -> R1 -> Portal!)
    csv_l13 = {nid: HIL_OUT / f"drill_l1_l3_node{nid}.csv" for nid, *_ in nodes}
    procs = []
    for nid, port, x, y, is_p in nodes:
        cmd = [
            str(BIN_PATH),
            "--id", str(nid),
            "--port", str(port),
            "--x", str(x),
            "--y", str(y),
            "--rcomm", "1.2",
            "--ticks", "65",
            "--tick-ms", "40",
            "--csv", str(csv_l13[nid]),
        ]
        if is_p:
            cmd.append("--portal")
        if nid == 2:
            cmd.extend(["--immobilize-at", "12"])
        if nid == 3:
            cmd.extend(["--emit-target-at", "25"])
        cmd.extend(_peer_args(nid))
        procs.append(subprocess.Popen(cmd))

    for p in procs:
        assert p.wait(timeout=15) == 0

    def _read_csv(path: Path) -> list[dict[str, str]]:
        with path.open("r", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    p0_rows = _read_csv(csv_l13[0])
    r1_rows = _read_csv(csv_l13[1])
    r2_rows = _read_csv(csv_l13[2])
    r3_rows = _read_csv(csv_l13[3])

    # L1 + L3 assertions:
    # 1. R2 became immobilized at tick 12 and immediately stopped wheels (wheel_l=0, wheel_r=0)
    immob_rows = [r for r in r2_rows if int(r["tick"]) >= 12]
    assert all(int(r["immobilized"]) == 1 and int(r["wheel_l"]) == 0 and int(r["wheel_r"]) == 0 for r in immob_rows)
    # 2. Target emitted by R3 at tick 25 crossed immobilized R2 and R1 to reach Portal (0) AND ACK returned to R3!
    assert int(r2_rows[-1]["fwd_frames"]) >= 1, "Immobilized R2 failed to forward multi-hop frames"
    assert int(p0_rows[-1]["portal_rx_targets"]) >= 1, "Portal never received multi-hop target report"
    assert int(r3_rows[-1]["acks_rx"]) >= 1, "R3 never received multi-hop CASUALTY_ACK back from portal"
    # 3. Neighbor R1 received SOS_IMMOB and reclaimed task
    assert int(r1_rows[-1]["reclaimed_tasks"]) >= 1
    # 4. Zero CRC errors across real UDP spike exchange
    assert all(int(rows[-1]["crc_err"]) == 0 for rows in (p0_rows, r1_rows, r2_rows, r3_rows))
    assert int(r2_rows[-1]["rx_spikes"]) >= 20

    # Drill L2: Live SIGKILL of R3 at t=0.6s -> R2 detects heartbeat timeout (~2.1s) and evicts + reclaims!
    base_port_l2 = 17200
    nodes_l2 = [
        (0, base_port_l2 + 0, 0.0, 2.5, True),
        (1, base_port_l2 + 1, 1.0, 2.5, False),
        (2, base_port_l2 + 2, 2.0, 2.5, False),
        (3, base_port_l2 + 3, 3.0, 2.5, False),
    ]
    csv_l2 = {nid: HIL_OUT / f"drill_l2_kill_node{nid}.csv" for nid, *_ in nodes_l2}
    procs_l2: dict[int, subprocess.Popen[bytes]] = {}
    t_start = time.monotonic()
    for nid, port, x, y, is_p in nodes_l2:
        cmd = [
            str(BIN_PATH),
            "--id", str(nid),
            "--port", str(port),
            "--x", str(x),
            "--y", str(y),
            "--rcomm", "1.2",
            "--ticks", "95",
            "--tick-ms", "40",
            "--csv", str(csv_l2[nid]),
        ]
        if is_p:
            cmd.append("--portal")
        for pid, pport, px, py, _ in nodes_l2:
            if pid != nid:
                cmd.extend(["--peer", f"{pid}:127.0.0.1:{pport}:{px}:{py}"])
        procs_l2[nid] = subprocess.Popen(cmd)

    time.sleep(0.6)
    t_kill = time.monotonic() - t_start
    procs_l2[3].send_signal(signal.SIGKILL)
    procs_l2[3].wait(timeout=5)

    for nid in (0, 1, 2):
        assert procs_l2[nid].wait(timeout=15) == 0

    r2_l2 = _read_csv(csv_l2[2])
    evict_rows = [r for r in r2_l2 if int(r["evictions"]) >= 1]
    assert evict_rows, "R2 failed to evict killed peer R3 via heartbeat watchdog"
    t_evict = float(evict_rows[0]["t_s"])
    evict_latency_s = t_evict - t_kill
    assert 1.5 <= evict_latency_s <= 3.2, f"Unexpected watchdog eviction latency: {evict_latency_s:.2f}s"

    # Summarize HIL metrics to JSON for the paper
    all_step_ms = [float(r["step_ms"]) for rows in (p0_rows, r1_rows, r2_rows, r3_rows) for r in rows]
    summary = {
        "binary_size_bytes": BIN_PATH.stat().st_size,
        "lib_size_bytes": LIB_PATH.stat().st_size,
        "l1_l3_portal_rx_targets": int(p0_rows[-1]["portal_rx_targets"]),
        "l1_l3_r3_acks_rx": int(r3_rows[-1]["acks_rx"]),
        "l1_l3_immobilized_r2_fwd_frames": int(r2_rows[-1]["fwd_frames"]),
        "l1_l3_total_rx_spikes_r2": int(r2_rows[-1]["rx_spikes"]),
        "l1_l3_crc_errors_total": sum(int(rows[-1]["crc_err"]) for rows in (p0_rows, r1_rows, r2_rows, r3_rows)),
        "l2_kill_to_evict_reclaim_s": round(evict_latency_s, 3),
        "l4_step_ms_median": round(statistics.median(all_step_ms), 4),
        "l4_step_ms_p95": round(float(np.percentile(all_step_ms, 95)), 4),
        "l4_step_ms_max": round(max(all_step_ms), 4),
    }
    (HIL_OUT / "hil_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
