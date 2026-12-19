"""Export NeuroMeshSNNCell to ONNX (opset 17) with explicit membrane I/O + parity/latency check."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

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

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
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

    # Latency benchmark (warm-up + timed loop)
    for _ in range(10):
        sess.run(None, feed)
    t0 = time.perf_counter()
    for _ in range(iters):
        sess.run(None, feed)
    mean_ms = (time.perf_counter() - t0) * 1000.0 / iters
    return max_err, mean_ms


def main() -> None:
    parser = argparse.ArgumentParser(description="Export NeuroMeshSNNCell to ONNX opset 17")
    parser.add_argument("--checkpoint", default="checkpoints/neuromesh_snn_bc.pt")
    parser.add_argument("--out", default="checkpoints/neuromesh_snn.onnx")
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


if __name__ == "__main__":
    main()
