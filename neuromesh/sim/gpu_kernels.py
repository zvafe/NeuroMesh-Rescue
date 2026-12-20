"""Custom Triton GPU kernels for NeuroMesh batched multi-hop exploration simulator.

Eliminates intermediate [B, N, R, RS] raycast allocations, scatter_reduce_ bottlenecks,
and multi-pass int8 belief-sharing clones on CUDA (sm_120 RTX 5060 Ti / any Triton GPU).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _raycast_mark_kernel(
    occ_ptr,        # [B, H, W] uint8
    bel_free_ptr,   # [B, N, H, W] uint8 (0 or 1; write-1 is race-free & idempotent)
    bel_wall_ptr,   # [B, N, H, W] uint8 (0 or 1; write-1 is race-free & idempotent)
    rx_ptr,         # [B, N] float32
    ry_ptr,         # [B, N] float32
    rth_ptr,        # [B, N] float32
    alive_ptr,      # [B, N] uint8/bool
    rel_ang_ptr,    # [R] float32
    B: int,
    N: int,
    H: int,
    W: int,
    R: int,
    inv_res: float,
    ray_step: float,
    RS: tl.constexpr,
):
    pid = tl.program_id(0)
    total = B * N * R
    if pid >= total:
        return
    r = pid % R
    bn = pid // R
    b = bn // N

    alive = tl.load(alive_ptr + bn)
    if alive == 0:
        return

    rx = tl.load(rx_ptr + bn)
    ry = tl.load(ry_ptr + bn)
    rth = tl.load(rth_ptr + bn)
    ang = rth + tl.load(rel_ang_ptr + r)
    dx = tl.cos(ang) * ray_step
    dy = tl.sin(ang) * ray_step

    occ_base = occ_ptr + b * H * W
    free_base = bel_free_ptr + bn * H * W
    wall_base = bel_wall_ptr + bn * H * W

    hit = False
    for s in range(RS):
        if not hit:
            px = rx + dx * s
            py = ry + dy * s
            gx = tl.math.floor(px * inv_res).to(tl.int32)
            gy = tl.math.floor(py * inv_res).to(tl.int32)
            in_b = (gx >= 0) & (gx < W) & (gy >= 0) & (gy < H)
            if not in_b:
                hit = True
            else:
                cell_idx = gy * W + gx
                occ = tl.load(occ_base + cell_idx)
                if occ != 0:
                    tl.store(wall_base + cell_idx, 1)
                    hit = True
                else:
                    tl.store(free_base + cell_idx, 1)


def triton_raycast_and_mark(
    occ: torch.Tensor,
    bel_free: torch.Tensor,
    bel_wall: torch.Tensor,
    rx: torch.Tensor,
    ry: torch.Tensor,
    rth: torch.Tensor,
    alive_mask: torch.Tensor,
    rel_angles: torch.Tensor,
    inv_res: float,
    ray_step: float,
    n_steps: int,
) -> None:
    """Fused in-place multi-ray FOV raycasting on GPU (zero temp allocations)."""
    B, N = rx.shape
    H, W = occ.shape[1], occ.shape[2]
    R = int(rel_angles.shape[0])
    total = B * N * R
    _raycast_mark_kernel[(total,)](
        occ,
        bel_free,
        bel_wall,
        rx,
        ry,
        rth,
        alive_mask.view(torch.uint8),
        rel_angles,
        B,
        N,
        H,
        W,
        R,
        inv_res,
        ray_step,
        RS=n_steps,
        num_warps=1,
    )


@triton.jit
def _component_share_kernel(
    in_free_ptr,     # [B, N, HW] uint8
    in_wall_ptr,     # [B, N, HW] uint8
    out_free_ptr,    # [B, N, HW] uint8
    out_wall_ptr,    # [B, N, HW] uint8
    union_free_ptr,  # [B, HW] uint8
    union_wall_ptr,  # [B, HW] uint8
    base_free_ptr,   # [B, HW] uint8
    base_wall_ptr,   # [B, HW] uint8
    reach_bits_ptr,  # [B, N] int32 bitmask (bit j set if robot i reaches j)
    alive_ptr,       # [B, N] uint8
    reach_base_ptr,  # [B, N] uint8
    HW: int,
    MAP_SHARE: tl.constexpr,
    MAX_N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    offs = pid_c * BLOCK + tl.arange(0, BLOCK)
    mask = offs < HW

    env_hw = pid_b * HW
    env_nhw = pid_b * MAX_N * HW

    # Load all alive/base flags for env b once in scalar regs
    u_f = tl.load(union_free_ptr + env_hw + offs, mask=mask, other=0)
    u_w = tl.load(union_wall_ptr + env_hw + offs, mask=mask, other=0)
    b_f = tl.load(base_free_ptr + env_hw + offs, mask=mask, other=0)
    b_w = tl.load(base_wall_ptr + env_hw + offs, mask=mask, other=0)

    # First pass: update union & base grids over all alive robots
    for j in range(MAX_N):
        al = tl.load(alive_ptr + pid_b * MAX_N + j)
        if al != 0:
            base_j = env_nhw + j * HW + offs
            fj = tl.load(in_free_ptr + base_j, mask=mask, other=0)
            wj = tl.load(in_wall_ptr + base_j, mask=mask, other=0)
            u_f = u_f | fj
            u_w = u_w | wj
            rb = tl.load(reach_base_ptr + pid_b * MAX_N + j)
            if rb != 0:
                b_f = b_f | fj
                b_w = b_w | wj

    tl.store(union_free_ptr + env_hw + offs, u_f, mask=mask)
    tl.store(union_wall_ptr + env_hw + offs, u_w, mask=mask)
    tl.store(base_free_ptr + env_hw + offs, b_f, mask=mask)
    tl.store(base_wall_ptr + env_hw + offs, b_w, mask=mask)

    if MAP_SHARE:
        # Second pass: transitive multi-hop OR-share across connected components
        for i in range(MAX_N):
            al_i = tl.load(alive_ptr + pid_b * MAX_N + i)
            out_i = env_nhw + i * HW + offs
            if al_i == 0:
                tl.store(out_free_ptr + out_i, 0, mask=mask)
                tl.store(out_wall_ptr + out_i, 0, mask=mask)
            else:
                rbits = tl.load(reach_bits_ptr + pid_b * MAX_N + i)
                acc_f = tl.load(in_free_ptr + out_i, mask=mask, other=0)
                acc_w = tl.load(in_wall_ptr + out_i, mask=mask, other=0)
                for j in range(MAX_N):
                    if ((rbits >> j) & 1) != 0:
                        in_j = env_nhw + j * HW + offs
                        acc_f = acc_f | tl.load(in_free_ptr + in_j, mask=mask, other=0)
                        acc_w = acc_w | tl.load(in_wall_ptr + in_j, mask=mask, other=0)
                tl.store(out_free_ptr + out_i, acc_f, mask=mask)
                tl.store(out_wall_ptr + out_i, acc_w, mask=mask)


def triton_component_share(
    in_free: torch.Tensor,
    in_wall: torch.Tensor,
    out_free: torch.Tensor,
    out_wall: torch.Tensor,
    union_free: torch.Tensor,
    union_wall: torch.Tensor,
    base_free: torch.Tensor,
    base_wall: torch.Tensor,
    reach_rr: torch.Tensor,
    alive_mask: torch.Tensor,
    reach_base: torch.Tensor,
    map_share: bool,
) -> None:
    """Single-launch fused transitive belief OR-sharing + union/base sync."""
    B, N, H, W = in_free.shape
    HW = H * W
    assert N <= 31, f"reach_bits is int32; got N={N}"
    bit_weights = (1 << torch.arange(N, device=in_free.device, dtype=torch.int32)).view(1, 1, N)
    eff_reach = (reach_rr & alive_mask.unsqueeze(1)).to(torch.int32)
    reach_bits = (eff_reach * bit_weights).sum(dim=-1, dtype=torch.int32).contiguous()
    BLOCK = 256
    grid = (B, triton.cdiv(HW, BLOCK))
    _component_share_kernel[grid](
        in_free,
        in_wall,
        out_free,
        out_wall,
        union_free,
        union_wall,
        base_free,
        base_wall,
        reach_bits,
        alive_mask.view(torch.uint8),
        reach_base.view(torch.uint8),
        HW,
        MAP_SHARE=map_share,
        MAX_N=N,
        BLOCK=BLOCK,
        num_warps=4,
    )


@triton.jit
def _raycast_mark_grid_kernel(
    occ_ptr,        # [B, H, W] uint8
    bel_free_ptr,   # [B, N, H, W] uint8
    bel_wall_ptr,   # [B, N, H, W] uint8
    rx_ptr,         # [B, N] float32
    ry_ptr,         # [B, N] float32
    rth_ptr,        # [B, N] float32
    alive_ptr,      # [B, N] uint8
    rel_ang_ptr,    # [R] float32
    B: int,
    N: int,
    H: int,
    W: int,
    R: int,
    inv_res: float,
    ray_step: float,
    RS: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Vectorized raycast: 1 thread-block processes all R rays of 1 robot (better occupancy!)."""
    bn = tl.program_id(0)
    if bn >= B * N:
        return
    if tl.load(alive_ptr + bn) == 0:
        return
    b = bn // N
    rx = tl.load(rx_ptr + bn)
    ry = tl.load(ry_ptr + bn)
    rth = tl.load(rth_ptr + bn)

    r_offs = tl.arange(0, BLOCK_R)
    r_mask = r_offs < R
    ang = rth + tl.load(rel_ang_ptr + r_offs, mask=r_mask, other=0.0)
    dx = tl.cos(ang) * ray_step
    dy = tl.sin(ang) * ray_step

    occ_base = occ_ptr + b * H * W
    free_base = bel_free_ptr + bn * H * W
    wall_base = bel_wall_ptr + bn * H * W

    active = r_mask
    for s in range(RS):
        px = rx + dx * s
        py = ry + dy * s
        gx = tl.math.floor(px * inv_res).to(tl.int32)
        gy = tl.math.floor(py * inv_res).to(tl.int32)
        in_b = (gx >= 0) & (gx < W) & (gy >= 0) & (gy < H)
        cur = active & in_b
        gxc = tl.minimum(tl.maximum(gx, 0), W - 1)
        gyc = tl.minimum(tl.maximum(gy, 0), H - 1)
        cell_idx = gyc * W + gxc
        occ = tl.load(occ_base + cell_idx, mask=cur, other=1)
        is_wall = cur & (occ != 0)
        is_free = cur & (occ == 0)
        tl.store(wall_base + cell_idx, 1, mask=is_wall)
        tl.store(free_base + cell_idx, 1, mask=is_free)
        active = is_free


def triton_raycast_fast(
    occ: torch.Tensor,
    bel_free: torch.Tensor,
    bel_wall: torch.Tensor,
    rx: torch.Tensor,
    ry: torch.Tensor,
    rth: torch.Tensor,
    alive_mask: torch.Tensor,
    rel_angles: torch.Tensor,
    inv_res: float,
    ray_step: float,
    n_steps: int,
) -> None:
    """Vectorized 1-block-per-robot multi-ray FOV raycasting (32-64 rays in parallel warp!)."""
    B, N = rx.shape
    H, W = occ.shape[1], occ.shape[2]
    R = int(rel_angles.shape[0])
    BLOCK_R = triton.next_power_of_2(R)
    _raycast_mark_grid_kernel[(B * N,)](
        occ,
        bel_free,
        bel_wall,
        rx,
        ry,
        rth,
        alive_mask.view(torch.uint8),
        rel_angles,
        B,
        N,
        H,
        W,
        R,
        inv_res,
        ray_step,
        RS=n_steps,
        BLOCK_R=BLOCK_R,
        num_warps=1 if BLOCK_R <= 32 else 2,
    )
