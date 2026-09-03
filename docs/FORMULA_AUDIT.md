# Formula audit — 2026-09-03

The report was rendered to page images and the displayed equations were checked against the implementation in `notebooks/direct_pv_verification.ipynb`.

| Statement | Result | Condition |
|---|---|---|
| `exp(x) = exp2(x log2(e))` | verified | finite FP64 test points in `[-20, 20]` |
| `q' = log2(e) q / sqrt(d)` converts a scaled natural-exponential score to base 2 | verified | `z_j = q'·k_j` |
| `sum_j 2^(z_j-A)v_j / sum_j 2^(z_j-A)` equals scaled-dot-product softmax attention | verified | the same finite `A` is used for all keys in a query row |
| `L,N` states from split-KV partitions can be summed without rescaling | verified | the same fixed `A` is used in every partition |
| `4·B·H·M·N·b` bytes | correct as an idealized count | naive full-prefill S/P, each written once and read once; not a measured HBM total |

The notebook’s executed FP64 tests cover non-causal attention, causal attention, tail tiles, `D=128`, and split-KV merging. These are correctness checks only; GPU time and actual HBM transactions require a kernel profiler.
