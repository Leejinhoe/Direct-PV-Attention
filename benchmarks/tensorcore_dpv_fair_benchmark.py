"""Tensor-Core Direct-PV attention experiment (forward-only, causal, FP16, D=128).

This file is intended to be copied into a recent NVIDIA Colab runtime.  It is a
benchmark scaffold, not a production attention implementation.  Its purpose is
to compare normalization/state-update algorithms *after* removing the scalar
QK bottleneck from earlier FC-ET prototypes.

All three custom modes use the same block layout and both matrix products are
``tl.dot`` operations:

    Q[BM,D] @ K[BN,D].T  -> score tile (kept on chip)
    P[BM,BN] @ V[BN,D]   -> output accumulator (kept on chip)

Neither S nor P is written to global memory.  Inputs and outputs use BHND
layout.  Arbitrary BHND strides are accepted, Hq/Hkv GQA is supported, and the
kernel currently requires causal self-attention with one common sequence length.

Modes:
  online : FlashAttention-style running row maximum and rescaling.
  ethi   : exact one-bank, monotone integer-anchor online normalization.  It
           retains only ``A = max(A, floor(tile_max))`` and never scans a tile
           for its minimum or manages a second accumulator bank.
  fixed  : one precomputed base-2 anchor per (batch, q-head, query position).
  fcet   : speculative fixed-anchor common path.  It records rows whose maximum
           relative exponent is outside [safe_min, safe_max].  If any row in a
           query tile escapes, that program recomputes the tile with online
           normalization before it stores output.  Thus unsafe fixed results are
           never exposed; the fallback granularity is one BM-row program.

Important benchmarking rule: ``--anchor-source oracle`` computes exact row
maxima using PyTorch, but that preparation is deliberately excluded from kernel
timing.  It is useful only for isolating the fixed update dataflow.  It is not an
end-to-end deployable speed result.  Use ``--anchor-source constant`` plus a
separately calibrated constant to exercise a realistic speculative FC-ET path,
and always report its row/block escape rates.
"""

from __future__ import annotations

import argparse
import contextlib
import math
import random
import statistics
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError as exc:  # pragma: no cover - exercised only on non-CUDA hosts
    raise SystemExit(
        "This experiment needs Triton. Select a recent NVIDIA GPU runtime in "
        "Colab, then install/upgrade PyTorch and Triton if necessary."
    ) from exc


LOG2E = 1.4426950408889634
MODE_ONLINE = 0
MODE_FIXED = 1
MODE_FCET = 2
MODE_ETHI = 3
MODE_IDS = {
    "online": MODE_ONLINE,
    "fixed": MODE_FIXED,
    "fcet": MODE_FCET,
    "ethi": MODE_ETHI,
}


@triton.jit
def _tc_dpv_fwd(
    q_ptr,
    k_ptr,
    v_ptr,
    anchor_ptr,
    out_ptr,
    escape_ptr,
    stride_qb: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_qn: tl.constexpr,
    stride_qd: tl.constexpr,
    stride_kb: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_kn: tl.constexpr,
    stride_kd: tl.constexpr,
    stride_vb: tl.constexpr,
    stride_vh: tl.constexpr,
    stride_vn: tl.constexpr,
    stride_vd: tl.constexpr,
    stride_ab: tl.constexpr,
    stride_ah: tl.constexpr,
    stride_an: tl.constexpr,
    stride_ob: tl.constexpr,
    stride_oh: tl.constexpr,
    stride_on: tl.constexpr,
    stride_od: tl.constexpr,
    stride_eb: tl.constexpr,
    stride_eh: tl.constexpr,
    stride_en: tl.constexpr,
    N_CTX: tl.constexpr,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    QK_SCALE2: tl.constexpr,
    MODE: tl.constexpr,
    SAFE_MIN_MAX_DELTA: tl.constexpr,
    SAFE_MAX_MAX_DELTA: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """One program computes BM causal query rows for one (batch, query head)."""
    tl.static_assert(HEAD_DIM == 128)
    tl.static_assert(BLOCK_M % 16 == 0)
    tl.static_assert(BLOCK_N % 16 == 0)

    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    batch = pid_bh // H_Q
    q_head = pid_bh - batch * H_Q
    group_size = H_Q // H_KV
    kv_head = q_head // group_size

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    valid_m = offs_m < N_CTX

    q_ptrs = (
        q_ptr
        + batch * stride_qb
        + q_head * stride_qh
        + offs_m[:, None] * stride_qn
        + offs_d[None, :] * stride_qd
    )
    q = tl.load(q_ptrs, mask=valid_m[:, None], other=0.0)

    # There are no valid causal keys beyond the last query row in this tile.
    # Triton's dynamic loop keeps later K/V blocks out of the program entirely.
    loop_end = tl.minimum((pid_m + 1) * BLOCK_M, N_CTX)

    # Literal mode IDs are used inside JIT code so this stays robust across
    # Triton versions that differ in how Python globals are captured.
    if MODE == 0:
        m_i = tl.full((BLOCK_M,), -float("inf"), tl.float32)
        l_i = tl.zeros((BLOCK_M,), tl.float32)
        acc = tl.zeros((BLOCK_M, HEAD_DIM), tl.float32)

        for start_n in tl.range(0, loop_end, BLOCK_N):
            start_n = tl.multiple_of(start_n, BLOCK_N)
            offs_n = start_n + tl.arange(0, BLOCK_N)
            valid_n = offs_n < N_CTX
            k_ptrs = (
                k_ptr
                + batch * stride_kb
                + kv_head * stride_kh
                + offs_n[:, None] * stride_kn
                + offs_d[None, :] * stride_kd
            )
            v_ptrs = (
                v_ptr
                + batch * stride_vb
                + kv_head * stride_vh
                + offs_n[:, None] * stride_vn
                + offs_d[None, :] * stride_vd
            )
            k = tl.load(k_ptrs, mask=valid_n[:, None], other=0.0)
            v = tl.load(v_ptrs, mask=valid_n[:, None], other=0.0)

            # Both inputs are FP16. This maps to Tensor Core MMA on NVIDIA GPUs.
            qk2 = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * QK_SCALE2
            active = (
                valid_m[:, None]
                & valid_n[None, :]
                & (offs_m[:, None] >= offs_n[None, :])
            )
            qk2 = tl.where(active, qk2, -1.0e6)

            tile_max = tl.max(qk2, axis=1)
            # Padded query lanes otherwise evaluate -inf - -inf.
            tile_max = tl.where(valid_m, tile_max, 0.0)
            m_new = tl.maximum(m_i, tile_max)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(qk2 - m_new[:, None])
            p = tl.where(active, p, 0.0)

            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(tl.float16), v, acc=acc, out_dtype=tl.float32)
            m_i = m_new

    elif MODE == 3:
        # ET-HI: when the lower exponent limit is inactive (as it was in the
        # T4 Qwen trace), FC-ET's two-sided range check reduces exactly to a
        # single monotone integer anchor.  For a causal tile b,
        #
        #   A_new = max(A_old, floor(max_j z_bj))
        #   (L, N) <- 2**(A_old-A_new) (L, N)
        #   (L, N) <- (L + sum 2**(z-A_new),
        #              N + sum 2**(z-A_new) V)
        #
        # Therefore no per-score floor/minimum, route selection, active-bank
        # bit, or second numerator bank is required.  ``tag_i`` has a very
        # negative sentinel only for the initially empty state; exp2 then
        # yields zero and correctly clears its zero-valued accumulator.
        tag_i = tl.full((BLOCK_M,), -1_000_000, tl.int32)
        l_i = tl.zeros((BLOCK_M,), tl.float32)
        acc = tl.zeros((BLOCK_M, HEAD_DIM), tl.float32)

        for start_n in tl.range(0, loop_end, BLOCK_N):
            start_n = tl.multiple_of(start_n, BLOCK_N)
            offs_n = start_n + tl.arange(0, BLOCK_N)
            valid_n = offs_n < N_CTX
            k_ptrs = (
                k_ptr
                + batch * stride_kb
                + kv_head * stride_kh
                + offs_n[:, None] * stride_kn
                + offs_d[None, :] * stride_kd
            )
            v_ptrs = (
                v_ptr
                + batch * stride_vb
                + kv_head * stride_vh
                + offs_n[:, None] * stride_vn
                + offs_d[None, :] * stride_vd
            )
            k = tl.load(k_ptrs, mask=valid_n[:, None], other=0.0)
            v = tl.load(v_ptrs, mask=valid_n[:, None], other=0.0)
            qk2 = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * QK_SCALE2
            active = (
                valid_m[:, None]
                & valid_n[None, :]
                & (offs_m[:, None] >= offs_n[None, :])
            )
            qk2 = tl.where(active, qk2, -1.0e6)
            tile_max = tl.max(qk2, axis=1)
            tile_max = tl.where(valid_m, tile_max, 0.0)
            tile_tag = tl.floor(tile_max).to(tl.int32)
            tag_new = tl.maximum(tag_i, tile_tag)
            alpha = tl.math.exp2((tag_i - tag_new).to(tl.float32))
            p = tl.math.exp2(qk2 - tag_new.to(tl.float32)[:, None])
            p = tl.where(active, p, 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(tl.float16), v, acc=acc, out_dtype=tl.float32)
            tag_i = tag_new

    else:
        anchor_ptrs = (
            anchor_ptr
            + batch * stride_ab
            + q_head * stride_ah
            + offs_m * stride_an
        )
        anchor2 = tl.load(anchor_ptrs, mask=valid_m, other=0.0).to(tl.float32)
        l_i = tl.zeros((BLOCK_M,), tl.float32)
        acc = tl.zeros((BLOCK_M, HEAD_DIM), tl.float32)
        if MODE == 2:
            row_max_delta = tl.full((BLOCK_M,), -float("inf"), tl.float32)

        for start_n in tl.range(0, loop_end, BLOCK_N):
            start_n = tl.multiple_of(start_n, BLOCK_N)
            offs_n = start_n + tl.arange(0, BLOCK_N)
            valid_n = offs_n < N_CTX
            k_ptrs = (
                k_ptr
                + batch * stride_kb
                + kv_head * stride_kh
                + offs_n[:, None] * stride_kn
                + offs_d[None, :] * stride_kd
            )
            v_ptrs = (
                v_ptr
                + batch * stride_vb
                + kv_head * stride_vh
                + offs_n[:, None] * stride_vn
                + offs_d[None, :] * stride_vd
            )
            k = tl.load(k_ptrs, mask=valid_n[:, None], other=0.0)
            v = tl.load(v_ptrs, mask=valid_n[:, None], other=0.0)
            qk2 = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * QK_SCALE2
            active = (
                valid_m[:, None]
                & valid_n[None, :]
                & (offs_m[:, None] >= offs_n[None, :])
            )
            delta = tl.where(active, qk2 - anchor2[:, None], -1.0e6)
            if MODE == 2:
                row_max_delta = tl.maximum(row_max_delta, tl.max(delta, axis=1))

            if MODE == 2:
                # An unsafe speculative tile will be discarded. Clamping avoids
                # FP16 infinities/NaNs before the online replay is selected.
                fixed_delta = tl.minimum(delta, SAFE_MAX_MAX_DELTA)
            else:
                fixed_delta = delta
            p = tl.math.exp2(fixed_delta)
            p = tl.where(active, p, 0.0)
            l_i += tl.sum(p, axis=1)
            acc = tl.dot(p.to(tl.float16), v, acc=acc, out_dtype=tl.float32)

        if MODE == 2:
            escape_rows = valid_m & (
                (row_max_delta < SAFE_MIN_MAX_DELTA)
                | (row_max_delta > SAFE_MAX_MAX_DELTA)
            )
            escape_values = escape_rows.to(tl.int32)
            escape_ptrs = (
                escape_ptr
                + batch * stride_eb
                + q_head * stride_eh
                + offs_m * stride_en
            )
            # Padded flag storage is initialized to zero on the host. Only real
            # query rows are written, which keeps pointer safety explicit.
            tl.store(escape_ptrs, escape_values, mask=valid_m)
            block_escape_count = tl.sum(escape_values, axis=0)

            # A block-uniform replay avoids exposing unstable fixed-anchor state.
            # The common path executes no running-max rescaling at all.
            if block_escape_count > 0:
                m_i = tl.full((BLOCK_M,), -float("inf"), tl.float32)
                l_i = tl.zeros((BLOCK_M,), tl.float32)
                acc = tl.zeros((BLOCK_M, HEAD_DIM), tl.float32)

                for start_n in tl.range(0, loop_end, BLOCK_N):
                    start_n = tl.multiple_of(start_n, BLOCK_N)
                    offs_n = start_n + tl.arange(0, BLOCK_N)
                    valid_n = offs_n < N_CTX
                    k_ptrs = (
                        k_ptr
                        + batch * stride_kb
                        + kv_head * stride_kh
                        + offs_n[:, None] * stride_kn
                        + offs_d[None, :] * stride_kd
                    )
                    v_ptrs = (
                        v_ptr
                        + batch * stride_vb
                        + kv_head * stride_vh
                        + offs_n[:, None] * stride_vn
                        + offs_d[None, :] * stride_vd
                    )
                    k = tl.load(k_ptrs, mask=valid_n[:, None], other=0.0)
                    v = tl.load(v_ptrs, mask=valid_n[:, None], other=0.0)
                    qk2 = (
                        tl.dot(q, tl.trans(k), out_dtype=tl.float32) * QK_SCALE2
                    )
                    active = (
                        valid_m[:, None]
                        & valid_n[None, :]
                        & (offs_m[:, None] >= offs_n[None, :])
                    )
                    qk2 = tl.where(active, qk2, -1.0e6)
                    tile_max = tl.max(qk2, axis=1)
                    tile_max = tl.where(valid_m, tile_max, 0.0)
                    m_new = tl.maximum(m_i, tile_max)
                    alpha = tl.math.exp2(m_i - m_new)
                    p = tl.math.exp2(qk2 - m_new[:, None])
                    p = tl.where(active, p, 0.0)
                    l_i = l_i * alpha + tl.sum(p, axis=1)
                    acc = acc * alpha[:, None]
                    acc = tl.dot(
                        p.to(tl.float16), v, acc=acc, out_dtype=tl.float32
                    )
                    m_i = m_new

    l_safe = tl.where(l_i > 0.0, l_i, 1.0)
    out = acc / l_safe[:, None]
    out_ptrs = (
        out_ptr
        + batch * stride_ob
        + q_head * stride_oh
        + offs_m[:, None] * stride_on
        + offs_d[None, :] * stride_od
    )
    tl.store(out_ptrs, out.to(tl.float16), mask=valid_m[:, None])


@dataclass(frozen=True)
class KernelConfig:
    block_m: int = 64
    block_n: int = 64
    num_warps: int = 4
    num_stages: int = 3

    @property
    def label(self) -> str:
        return (
            f"BM{self.block_m}_BN{self.block_n}_W{self.num_warps}"
            f"_S{self.num_stages}"
        )


def _validate_inputs(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        raise ValueError("q, k, and v must be CUDA tensors")
    if q.dtype != torch.float16 or k.dtype != torch.float16 or v.dtype != torch.float16:
        raise ValueError("this experiment intentionally requires FP16 q/k/v")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("expected BHND tensors")
    b, hq, n, d = q.shape
    bk, hkv, nk, dk = k.shape
    if v.shape != (b, hkv, n, d) or (bk, nk, dk) != (b, n, d):
        raise ValueError("expected q=[B,Hq,N,D], k=v=[B,Hkv,N,D]")
    if d != 128:
        raise ValueError("HEAD_DIM must be 128")
    if hq % hkv:
        raise ValueError("GQA requires Hq divisible by Hkv")


def launch_tc_dpv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    anchor2: torch.Tensor,
    out: torch.Tensor,
    escape: torch.Tensor,
    *,
    mode: str,
    config: KernelConfig,
    safe_min_max_delta: float = -2.0,
    safe_max_max_delta: float = 0.0,
) -> torch.Tensor:
    """Launch into preallocated ``out`` and ``escape`` tensors.

    ``anchor2`` is measured in base-2 score units. ``escape`` must have shape
    [B,Hq,ceil_div(N,BM)*BM], allowing the kernel to write padded row lanes.
    """
    _validate_inputs(q, k, v)
    if mode not in MODE_IDS:
        raise ValueError(f"unknown mode {mode!r}; choose from {tuple(MODE_IDS)}")
    for label, size in (("BLOCK_M", config.block_m), ("BLOCK_N", config.block_n)):
        if size < 16 or size & (size - 1):
            raise ValueError(f"{label} must be a power of two >= 16")
    b, hq, n, d = q.shape
    hkv = k.shape[1]
    padded_n = triton.cdiv(n, config.block_m) * config.block_m
    if anchor2.shape != (b, hq, n) or anchor2.dtype != torch.float32:
        raise ValueError("anchor2 must be contiguous/logical [B,Hq,N] float32")
    if out.shape != q.shape or out.dtype != torch.float16:
        raise ValueError("out must be preallocated FP16 with q.shape")
    if escape.shape != (b, hq, padded_n) or escape.dtype != torch.int32:
        raise ValueError("escape must be int32 [B,Hq,padded_N]")
    if not (anchor2.is_cuda and out.is_cuda and escape.is_cuda):
        raise ValueError("anchor2, out, and escape must be CUDA tensors")
    if safe_min_max_delta > safe_max_max_delta:
        raise ValueError("safe_min_max_delta must be <= safe_max_max_delta")

    grid = (triton.cdiv(n, config.block_m), b * hq)
    _tc_dpv_fwd[grid](
        q,
        k,
        v,
        anchor2,
        out,
        escape,
        *q.stride(),
        *k.stride(),
        *v.stride(),
        *anchor2.stride(),
        *out.stride(),
        *escape.stride(),
        N_CTX=n,
        H_Q=hq,
        H_KV=hkv,
        HEAD_DIM=d,
        QK_SCALE2=LOG2E / math.sqrt(d),
        MODE=MODE_IDS[mode],
        SAFE_MIN_MAX_DELTA=safe_min_max_delta,
        SAFE_MAX_MAX_DELTA=safe_max_max_delta,
        BLOCK_M=config.block_m,
        BLOCK_N=config.block_n,
        num_warps=config.num_warps,
        num_stages=config.num_stages,
    )
    return out


@torch.no_grad()
def oracle_row_anchor2(
    q: torch.Tensor,
    k: torch.Tensor,
    *,
    query_chunk: int = 128,
) -> torch.Tensor:
    """Diagnostic ceil(row max) anchor; never include this in fixed timing."""
    _validate_inputs(q, k, k)
    b, hq, n, d = q.shape
    hkv = k.shape[1]
    group_size = hq // hkv
    k_for_q = k.repeat_interleave(group_size, dim=1)
    result = torch.empty((b, hq, n), device=q.device, dtype=torch.float32)
    key_index = torch.arange(n, device=q.device)
    scale2 = LOG2E / math.sqrt(d)
    for start in range(0, n, query_chunk):
        stop = min(start + query_chunk, n)
        scores2 = torch.matmul(
            q[:, :, start:stop].float(), k_for_q.float().transpose(-1, -2)
        ) * scale2
        query_index = torch.arange(start, stop, device=q.device)
        causal = key_index[None, :] <= query_index[:, None]
        scores2.masked_fill_(~causal[None, None, :, :], -float("inf"))
        result[:, :, start:stop] = scores2.amax(dim=-1).ceil()
    return result


def constant_anchor2(
    q: torch.Tensor,
    value: float,
) -> torch.Tensor:
    b, hq, n, _ = q.shape
    return torch.full((b, hq, n), value, device=q.device, dtype=torch.float32)


@torch.no_grad()
def inject_block_escapes(
    anchor2: torch.Tensor,
    *,
    block_m: int,
    fraction: float,
    seed: int,
) -> torch.Tensor:
    """Lower selected block anchors by 2, for controlled fallback-cost sweeps."""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("escape fraction must be in [0,1]")
    if fraction == 0.0:
        return anchor2
    b, h, n = anchor2.shape
    n_blocks = math.ceil(n / block_m)
    count = round(b * h * n_blocks * fraction)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    selected = torch.randperm(b * h * n_blocks, generator=generator)[:count]
    # This is setup code outside the timed section; explicit indexing is clearer
    # than hiding a device synchronization in the benchmark loop.
    modified = anchor2.clone()
    for flat in selected.tolist():
        block = flat % n_blocks
        head = (flat // n_blocks) % h
        batch = flat // (n_blocks * h)
        lo = block * block_m
        hi = min(lo + block_m, n)
        modified[batch, head, lo:hi] -= 2.0
    return modified


def sdpa_reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Run causal SDPA with the same compact GQA layout or fail explicitly."""
    enable_gqa = q.shape[1] != k.shape[1]
    if not enable_gqa:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    try:
        return F.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=True
        )
    except TypeError as exc:  # older PyTorch without enable_gqa
        raise RuntimeError(
            "This fair benchmark requires native compact-GQA SDPA. Upgrade "
            "PyTorch; do not hide K/V repeat_interleave inside timing."
        ) from exc


@contextlib.contextmanager
def force_flash_sdpa():
    """Require the CUDA Flash SDPA backend rather than silently timing math."""
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):
            yield
    except ImportError:
        with torch.backends.cuda.sdp_kernel(
            enable_flash=True,
            enable_math=False,
            enable_mem_efficient=False,
        ):
            yield


def cuda_time_ms(
    fn: Callable[[], object],
    *,
    warmup: int,
    iterations: int,
    repeats: int = 5,
) -> Tuple[float, Sequence[float]]:
    """Median CUDA-event time; allocations/setup must live outside ``fn``."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / iterations)
    return statistics.median(samples), samples


def paired_cuda_times_ms(
    providers: Dict[str, Callable[[], object]],
    *,
    warmup: int,
    iterations: int,
    repeats: int = 7,
    seed: int = 0,
) -> Dict[str, Tuple[float, Sequence[float]]]:
    """Interleaved CUDA-event timing to reduce clock/thermal order bias."""
    for fn in providers.values():
        for _ in range(warmup):
            fn()
    torch.cuda.synchronize()

    samples: Dict[str, list] = {name: [] for name in providers}
    rng = random.Random(seed)
    names = list(providers)
    for _ in range(repeats):
        rng.shuffle(names)
        for name in names:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iterations):
                providers[name]()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) / iterations)

    return {
        name: (statistics.median(values), tuple(values))
        for name, values in samples.items()
    }


def error_summary(actual: torch.Tensor, reference: torch.Tensor) -> Dict[str, float]:
    a = actual.float()
    r = reference.float()
    diff = a - r
    denom = r.abs().clamp_min(1.0e-3)
    return {
        "max_abs": diff.abs().max().item(),
        "mean_abs": diff.abs().mean().item(),
        "rmse": diff.square().mean().sqrt().item(),
        "max_rel@1e-3": (diff.abs() / denom).max().item(),
    }


def candidate_configs() -> Iterable[KernelConfig]:
    # Register pressure varies with Triton/GPU. Do not assume one universal best.
    yield KernelConfig(64, 32, 4, 3)
    yield KernelConfig(64, 64, 4, 3)
    yield KernelConfig(64, 64, 8, 3)
    yield KernelConfig(128, 32, 4, 3)
    yield KernelConfig(128, 64, 8, 3)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=1)
    # v17's Qwen3-0.6B trace used Hq=16, Hkv=8, D=128.
    parser.add_argument("--q-heads", type=int, default=16)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--seq", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--block-m", type=int, default=64)
    parser.add_argument("--block-n", type=int, default=64)
    parser.add_argument("--warps", type=int, default=4)
    parser.add_argument("--stages", type=int, default=3)
    parser.add_argument(
        "--anchor-source", choices=("oracle", "constant"), default="oracle"
    )
    parser.add_argument("--constant-anchor2", type=float, default=8.0)
    parser.add_argument("--safe-min", type=float, default=-2.0)
    parser.add_argument("--safe-max", type=float, default=0.0)
    parser.add_argument(
        "--inject-escape-fraction",
        type=float,
        default=0.0,
        help="diagnostic: force this fraction of query blocks to miss low",
    )
    parser.add_argument(
        "--sweep", action="store_true", help="time several BM/BN/warp choices"
    )
    return parser.parse_args()


def benchmark_tensors(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    args: argparse.Namespace,
    *,
    case_name: str = "provided tensors",
) -> Dict[str, object]:
    """Benchmark an existing BHND FP16 causal GQA case.

    This entry point lets a Colab notebook pass real post-RoPE Q/K/V tensors
    instead of replacing the experiment with a synthetic distribution.
    """
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not found. Run this file in an NVIDIA Colab runtime.")
    if torch.cuda.get_device_capability()[0] < 7:
        raise SystemExit("Tensor Core FP16 requires compute capability >= 7.0")
    _validate_inputs(q, k, v)
    args = argparse.Namespace(**vars(args))
    args.batch, args.q_heads, args.seq, _ = q.shape
    args.kv_heads = k.shape[1]
    device = q.device

    config = KernelConfig(
        args.block_m, args.block_n, args.warps, args.stages
    )
    if args.anchor_source == "oracle":
        anchor2 = oracle_row_anchor2(q, k)
        anchor_note = "oracle ceil(row-max), preparation EXCLUDED"
    else:
        anchor2 = constant_anchor2(q, args.constant_anchor2)
        anchor_note = f"constant base-2 anchor={args.constant_anchor2:g}"
    anchor2 = inject_block_escapes(
        anchor2,
        block_m=config.block_m,
        fraction=args.inject_escape_fraction,
        seed=args.seed + 1,
    )

    padded_n = triton.cdiv(args.seq, config.block_m) * config.block_m
    outputs = {
        name: torch.empty_like(q)
        for name in ("online", "ethi", "fixed", "fcet")
    }
    escapes = {
        name: torch.zeros(
            (args.batch, args.q_heads, padded_n),
            device=device,
            dtype=torch.int32,
        )
        for name in outputs
    }

    def custom_call(name: str, cfg: KernelConfig = config) -> torch.Tensor:
        return launch_tc_dpv(
            q,
            k,
            v,
            anchor2,
            outputs[name],
            escapes[name],
            mode=name,
            config=cfg,
            safe_min_max_delta=args.safe_min,
            safe_max_max_delta=args.safe_max,
        )

    # Compile first. All subsequent error/timing measurements use preallocated
    # output buffers and perform no anchor construction or Python-side masking.
    for name in outputs:
        custom_call(name)
    torch.cuda.synchronize()

    with force_flash_sdpa():
        reference = sdpa_reference(q, k, v)
    for name in outputs:
        custom_call(name)
    torch.cuda.synchronize()

    print(f"case: {case_name}")
    print(
        f"GPU: {torch.cuda.get_device_name()} "
        f"capability={torch.cuda.get_device_capability()}"
    )
    print(
        f"PyTorch={torch.__version__}, Triton={triton.__version__}, "
        f"CUDA={torch.version.cuda}"
    )
    print(
        f"shape: q={tuple(q.shape)} kv={tuple(k.shape)} dtype=fp16 causal=True; "
        f"config={config.label}"
    )
    print(f"anchor: {anchor_note}")
    print(
        f"FC-ET safety interval for row max(score2-anchor2): "
        f"[{args.safe_min:g}, {args.safe_max:g}]"
    )

    for name, out in outputs.items():
        metrics = error_summary(out, reference)
        metric_text = ", ".join(f"{k}={v:.4e}" for k, v in metrics.items())
        print(f"accuracy {name:>6}: {metric_text}")

    row_flags = escapes["fcet"][:, :, : args.seq]
    block_flags = escapes["fcet"].reshape(
        args.batch, args.q_heads, padded_n // config.block_m, config.block_m
    ).amax(dim=-1)
    row_escape_rate = row_flags.float().mean().item()
    block_escape_rate = block_flags.float().mean().item()
    print(
        f"FC-ET escapes: rows={100*row_escape_rate:.3f}% "
        f"blocks={100*block_escape_rate:.3f}% (fallback cost is block-granular)"
    )

    # All providers are interleaved in randomized round order. This avoids the
    # 0.240 ms vs 0.147 ms same-N drift seen in the old notebook's separate
    # primary and sequence tables. SDPA returns a fresh output tensor; custom
    # outputs are preallocated. CUDA events measure device work, and this
    # unavoidable API asymmetry remains explicitly disclosed.
    providers = {
        "online": lambda: custom_call("online"),
        "ethi": lambda: custom_call("ethi"),
        "fixed": lambda: custom_call("fixed"),
        "fcet": lambda: custom_call("fcet"),
        "sdpa_flash": lambda: sdpa_reference(q, k, v),
    }
    with force_flash_sdpa():
        paired = paired_cuda_times_ms(
            providers,
            warmup=args.warmup,
            iterations=args.iters,
            repeats=7,
            seed=args.seed,
        )
    timings: Dict[str, float] = {}
    for name, (median, samples) in paired.items():
        timings[name] = median
        print(
            f"time {name:>10}: {median:.4f} ms  "
            f"samples={[round(x, 4) for x in samples]}"
        )
    sdpa_ms = timings["sdpa_flash"]
    for name in outputs:
        print(
            f"ratio {name:>6}/sdpa_flash: {timings[name] / sdpa_ms:.3f}x"
        )
    causal_pairs = args.seq * (args.seq + 1) / 2
    total_flops = 4.0 * args.batch * args.q_heads * causal_pairs * 128
    for name, elapsed_ms in timings.items():
        tflops = total_flops / (elapsed_ms * 1.0e-3) / 1.0e12
        print(f"throughput {name:>10}: {tflops:.2f} TFLOP/s")

    if args.sweep:
        print("\nconfiguration sweep (online/ethi/fixed/fcet, same configuration):")
        for cfg in candidate_configs():
            padded = triton.cdiv(args.seq, cfg.block_m) * cfg.block_m
            local_out = {name: torch.empty_like(q) for name in outputs}
            local_escape = {
                name: torch.zeros(
                    (args.batch, args.q_heads, padded),
                    device=device,
                    dtype=torch.int32,
                )
                for name in outputs
            }

            def call_local(name: str) -> torch.Tensor:
                return launch_tc_dpv(
                    q,
                    k,
                    v,
                    anchor2,
                    local_out[name],
                    local_escape[name],
                    mode=name,
                    config=cfg,
                    safe_min_max_delta=args.safe_min,
                    safe_max_max_delta=args.safe_max,
                )

            row = []
            try:
                for mode in outputs:
                    call_local(mode)
                torch.cuda.synchronize()
                for mode in outputs:
                    value, _ = cuda_time_ms(
                        lambda mode=mode: call_local(mode),
                        warmup=max(5, args.warmup // 5),
                        iterations=max(20, args.iters // 2),
                        repeats=3,
                    )
                    row.append(f"{mode}={value:.4f}ms")
                print(f"  {cfg.label}: " + ", ".join(row))
            except triton.runtime.errors.OutOfResources as exc:
                print(f"  {cfg.label}: skipped ({exc})")

    return {
        "case": case_name,
        "config": config,
        "timings_ms": timings,
        "row_escape_rate": row_escape_rate,
        "block_escape_rate": block_escape_rate,
        "outputs": outputs,
        "reference": reference,
        "anchor2": anchor2,
    }


def run(args: argparse.Namespace) -> Dict[str, object]:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not found. Run this file in an NVIDIA Colab runtime.")
    if args.q_heads % args.kv_heads:
        raise SystemExit("--q-heads must be divisible by --kv-heads")

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    shape_q = (args.batch, args.q_heads, args.seq, 128)
    shape_kv = (args.batch, args.kv_heads, args.seq, 128)
    q = torch.randn(shape_q, device=device, dtype=torch.float16)
    k = torch.randn(shape_kv, device=device, dtype=torch.float16)
    v = torch.randn(shape_kv, device=device, dtype=torch.float16)
    return benchmark_tensors(q, k, v, args, case_name="synthetic FP16")


if __name__ == "__main__":
    run(parse_args())
