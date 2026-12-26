"""Export NeuroMeshSNNCell to ONNX (opset 17) with explicit membrane I/O + parity/latency check."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from neuromesh.baselines.dense_gnn import DenseGNNBaseline
from neuromesh.baselines.gru_gnn import GRUGNNBaseline
from neuromesh.core.snn_cell import EDGE_FEAT_DIM, NODE_FEAT_DIM, NeuroMeshSNNCell


def export_snn_to_onnx(
    model: NeuroMeshSNNCell,
    output_path: str | Path,
    opset_version: int = 17,
) -> Path:
    """Export trained local robot cell to ONNX with explicit U1/U2 membrane I/O."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    model.cpu()

    n_nodes = 8
    n_edges = 14
    dummy_x = torch.randn(n_nodes, NODE_FEAT_DIM, dtype=torch.float32)
    src = torch.arange(n_edges, dtype=torch.long) % n_nodes
    dst = (src + 1) % n_nodes
    dummy_edge_index = torch.stack([src, dst], dim=0)
    dummy_edge_attr = torch.rand(n_edges, EDGE_FEAT_DIM, dtype=torch.float32)
    dummy_u1, dummy_u2 = model.init_membranes(n_nodes)
    dummy_dt = torch.tensor(0.5, dtype=torch.float32)

    torch.onnx.export(
        model,
        (dummy_x, dummy_edge_index, dummy_edge_attr, dummy_u1, dummy_u2, dummy_dt),
        str(out),
        input_names=["x", "edge_index", "edge_attr", "u1_in", "u2_in", "dt"],
        output_names=["logits", "u1_out", "u2_out", "firing_rate"],
        dynamic_axes={
            "x": {0: "num_nodes"},
            "edge_index": {1: "num_edges"},
            "edge_attr": {0: "num_edges"},
            "u1_in": {0: "num_nodes"},
            "u2_in": {0: "num_nodes"},
            "logits": {0: "num_nodes"},
            "u1_out": {0: "num_nodes"},
            "u2_out": {0: "num_nodes"},
            "firing_rate": {0: "num_nodes"},
        },
        opset_version=opset_version,
        do_constant_folding=True,
        dynamo=False,
    )
    return out


def export_dense_gnn_to_onnx(
    model: DenseGNNBaseline,
    output_path: str | Path,
    opset_version: int = 17,
) -> Path:
    """Export DenseGNNBaseline to ONNX opset 17 with dynamic node/edge axes."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    model.cpu()

    n_nodes = 8
    n_edges = 14
    dummy_x = torch.randn(n_nodes, NODE_FEAT_DIM, dtype=torch.float32)
    src = torch.arange(n_edges, dtype=torch.long) % n_nodes
    dst = (src + 1) % n_nodes
    dummy_edge_index = torch.stack([src, dst], dim=0)
    dummy_edge_attr = torch.rand(n_edges, EDGE_FEAT_DIM, dtype=torch.float32)

    torch.onnx.export(
        model,
        (dummy_x, dummy_edge_index, dummy_edge_attr),
        str(out),
        input_names=["x", "edge_index", "edge_attr"],
        output_names=["logits"],
        dynamic_axes={
            "x": {0: "num_nodes"},
            "edge_index": {1: "num_edges"},
            "edge_attr": {0: "num_edges"},
            "logits": {0: "num_nodes"},
        },
        opset_version=opset_version,
        do_constant_folding=True,
        dynamo=False,
    )
    return out


def export_gru_gnn_to_onnx(
    model: GRUGNNBaseline,
    output_path: str | Path,
    opset_version: int = 17,
) -> Path:
    """Export stateful GRUGNNBaseline to ONNX opset 17 with explicit h_in/h_out I/O."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    model.cpu()

    n_nodes = 8
    n_edges = 14
    dummy_x = torch.randn(n_nodes, NODE_FEAT_DIM, dtype=torch.float32)
    src = torch.arange(n_edges, dtype=torch.long) % n_nodes
    dst = (src + 1) % n_nodes
    dummy_edge_index = torch.stack([src, dst], dim=0)
    dummy_edge_attr = torch.rand(n_edges, EDGE_FEAT_DIM, dtype=torch.float32)
    dummy_h = model.init_hidden(n_nodes)
    dummy_dt = torch.tensor(0.5, dtype=torch.float32)

    torch.onnx.export(
        model,
        (dummy_x, dummy_edge_index, dummy_edge_attr, dummy_h, dummy_dt),
        str(out),
        input_names=["x", "edge_index", "edge_attr", "h_in", "dt"],
        output_names=["logits", "h_out"],
        dynamic_axes={
            "x": {0: "num_nodes"},
            "edge_index": {1: "num_edges"},
            "edge_attr": {0: "num_edges"},
            "h_in": {0: "num_nodes"},
            "logits": {0: "num_nodes"},
            "h_out": {0: "num_nodes"},
        },
        opset_version=opset_version,
        do_constant_folding=True,
        dynamo=False,
    )
    return out


def verify_onnx_parity_and_latency(
    model: NeuroMeshSNNCell,
    onnx_path: str | Path,
    num_nodes: int = 20,
    num_edges: int = 44,
    iters: int = 100,
) -> tuple[float, float]:
    """Compare PyTorch vs. ONNX Runtime outputs and measure CPU single-step latency (ms)."""
    model.eval()
    rng = np.random.default_rng(42)
    x = torch.from_numpy(rng.standard_normal((num_nodes, NODE_FEAT_DIM)).astype(np.float32))
    src = torch.arange(num_edges, dtype=torch.long) % num_nodes
    dst = (src + 1) % num_nodes
    edge_index = torch.stack([src, dst], dim=0)
    edge_attr = torch.from_numpy(rng.random((num_edges, EDGE_FEAT_DIM)).astype(np.float32))
    u1, u2 = model.init_membranes(num_nodes)
    dt = torch.tensor(0.5, dtype=torch.float32)

    with torch.no_grad():
        pt_logits, pt_u1, pt_u2, pt_fr = model(x, edge_index, edge_attr, u1, u2, dt)

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    feed = {
        "x": x.numpy(),
        "edge_index": edge_index.numpy(),
        "edge_attr": edge_attr.numpy(),
        "u1_in": u1.numpy(),
        "u2_in": u2.numpy(),
        "dt": dt.numpy(),
    }
    ort_logits, ort_u1, ort_u2, ort_fr = sess.run(None, feed)

    max_err = float(
        max(
            np.max(np.abs(pt_logits.numpy() - ort_logits)),
            np.max(np.abs(pt_u1.numpy() - ort_u1)),
            np.max(np.abs(pt_u2.numpy() - ort_u2)),
            np.max(np.abs(pt_fr.numpy() - ort_fr)),
        )
    )

    for _ in range(10):
        sess.run(None, feed)
    t0 = time.perf_counter()
    for _ in range(iters):
        sess.run(None, feed)
    mean_ms = (time.perf_counter() - t0) * 1000.0 / iters
    return max_err, mean_ms


def verify_dense_onnx_parity(
    model: DenseGNNBaseline,
    onnx_path: str | Path,
    num_nodes: int = 20,
    num_edges: int = 44,
) -> float:
    """Return max absolute error between PyTorch DenseGNNBaseline and ONNX Runtime."""
    model.eval()
    rng = np.random.default_rng(42)
    x = torch.from_numpy(rng.standard_normal((num_nodes, NODE_FEAT_DIM)).astype(np.float32))
    src = torch.arange(num_edges, dtype=torch.long) % num_nodes
    dst = (src + 1) % num_nodes
    edge_index = torch.stack([src, dst], dim=0)
    edge_attr = torch.from_numpy(rng.random((num_edges, EDGE_FEAT_DIM)).astype(np.float32))
    with torch.no_grad():
        pt_logits = model(x, edge_index, edge_attr)
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    (ort_logits,) = sess.run(None, {"x": x.numpy(), "edge_index": edge_index.numpy(), "edge_attr": edge_attr.numpy()})
    return float(np.max(np.abs(pt_logits.numpy() - ort_logits)))


def verify_gru_onnx_parity(
    model: GRUGNNBaseline,
    onnx_path: str | Path,
    num_nodes: int = 20,
    num_edges: int = 44,
) -> float:
    """Return max absolute error between PyTorch GRUGNNBaseline and ONNX Runtime."""
    model.eval()
    rng = np.random.default_rng(42)
    x = torch.from_numpy(rng.standard_normal((num_nodes, NODE_FEAT_DIM)).astype(np.float32))
    src = torch.arange(num_edges, dtype=torch.long) % num_nodes
    dst = (src + 1) % num_nodes
    edge_index = torch.stack([src, dst], dim=0)
    edge_attr = torch.from_numpy(rng.random((num_edges, EDGE_FEAT_DIM)).astype(np.float32))
    h_in = model.init_hidden(num_nodes)
    dt = torch.tensor(0.5, dtype=torch.float32)
    with torch.no_grad():
        pt_logits, pt_h = model(x, edge_index, edge_attr, h_in, dt)
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    ort_logits, ort_h = sess.run(
        None,
        {"x": x.numpy(), "edge_index": edge_index.numpy(), "edge_attr": edge_attr.numpy(), "h_in": h_in.numpy(), "dt": dt.numpy()},
    )
    return float(max(np.max(np.abs(pt_logits.numpy() - ort_logits)), np.max(np.abs(pt_h.numpy() - ort_h))))


def main() -> None:
    parser = argparse.ArgumentParser(description="Export NeuroMesh models to ONNX opset 17")
    parser.add_argument("--checkpoint", default="checkpoints/neuromesh_snn_ppo.pt")
    parser.add_argument("--dense-checkpoint", default="checkpoints/dense_gnn_bc.pt")
    parser.add_argument("--gru-checkpoint", default="checkpoints/gru_gine_bc.pt")
    parser.add_argument("--out", default="checkpoints/neuromesh_snn.onnx")
    parser.add_argument("--dense-out", default="checkpoints/dense_gnn.onnx")
    parser.add_argument("--gru-out", default="checkpoints/gru_gine.onnx")
    parser.add_argument("--export-all", action="store_true", help="Export SNN, DenseGNN, and GRU-GINE symmetrically")
    parser.add_argument("--tag", default=None, help="Optional version tag appended to output filename")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing ONNX file")
    args = parser.parse_args()

    out_path = Path(args.out)
    if args.tag:
        out_path = out_path.with_stem(f"{out_path.stem}_{args.tag}")
    if out_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing ONNX file {out_path}. "
            "Pass --tag <name>, a new --out path, or --overwrite."
        )

    model = NeuroMeshSNNCell()
    ckpt = Path(args.checkpoint)
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        print(f"[ONNX] Loaded checkpoint {ckpt}")
    exported = export_snn_to_onnx(model, out_path)
    max_err, mean_ms = verify_onnx_parity_and_latency(model, exported)
    print(f"[ONNX] Exported {exported} | max_abs_err={max_err:.2e} | CPU latency={mean_ms:.3f} ms/step")

    if args.export_all:
        dense = DenseGNNBaseline()
        dckpt = Path(args.dense_checkpoint)
        if dckpt.exists():
            dense.load_state_dict(torch.load(dckpt, map_location="cpu", weights_only=True))
        d_out = export_dense_gnn_to_onnx(dense, args.dense_out)
        d_err = verify_dense_onnx_parity(dense, d_out)
        print(f"[ONNX] Exported {d_out} | max_abs_err={d_err:.2e}")

        gru = GRUGNNBaseline()
        gckpt = Path(args.gru_checkpoint)
        if gckpt.exists():
            gru.load_state_dict(torch.load(gckpt, map_location="cpu", weights_only=True))
        g_out = export_gru_gnn_to_onnx(gru, args.gru_out)
        g_err = verify_gru_onnx_parity(gru, g_out)
        print(f"[ONNX] Exported {g_out} | max_abs_err={g_err:.2e}")


if __name__ == "__main__":
    main()
