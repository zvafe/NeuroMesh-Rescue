"""Export trained NeuroMeshSNNCell PyTorch checkpoint to a pure C99 header."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch


def export_weights_to_c_header(ckpt_path: Path, out_header: Path) -> int:
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    total_params = 0
    lines = [
        "/* Auto-generated from NeuroMesh PyTorch checkpoint. Do not edit by hand. */",
        "#ifndef NEUROMESH_SNN_WEIGHTS_H",
        "#define NEUROMESH_SNN_WEIGHTS_H",
        "",
    ]
    for name, tensor in state.items():
        cname = "W_" + name.replace(".", "_")
        arr = tensor.detach().cpu().numpy().astype(np.float32).ravel()
        total_params += int(arr.size)
        vals = ",".join(f"{float(v):.8e}f" for v in arr)
        lines.append(f"static const float {cname}[{arr.size}] = {{{vals}}};")
    lines.extend(["", f"#define SNN_TOTAL_PARAMS {total_params}", "#endif /* NEUROMESH_SNN_WEIGHTS_H */", ""])
    out_header.parent.mkdir(parents=True, exist_ok=True)
    out_header.write_text("\n".join(lines), encoding="utf-8")
    return total_params


def main() -> None:
    parser = argparse.ArgumentParser(description="Export NeuroMesh SNN checkpoint to C99 header.")
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "checkpoints" / "neuromesh_snn_ppo.pt",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "snn_weights.h",
    )
    args = parser.parse_args()
    n = export_weights_to_c_header(args.ckpt, args.out)
    print(f"Exported {n} float32 parameters to {args.out}")


if __name__ == "__main__":
    main()
