# TernOCL int2 MoE on Intel Panther Lake VM — 2026-12-03

VM `pdx88-pr0748`; Intel Graphics driver `32.0.101.8724`, Core Ultra 5 338H,
DDR5-5600 dual-channel (89.6 GB/s theoretical peak). Existing `moe-ab3` binary
and kernels. No benchmark or serving process was present immediately before the
runs. This is a synthetic full GLM-5.3-Flash **MoE block shape**, not a full-model
generation result. E=288, top-k=8, H=4096, I=2048, 16 rotating routing sets.

Commands, from `C:\Users\devcloud\moe-ab3`:

```text
moe_ab.exe --kdir kernels --t 1 --verify-all --neg-control --iters 10
moe_ab.exe --kdir kernels --t 8 --iters 100 --only ours,ternocl
moe_ab.exe --kdir kernels --t 512 --iters 20 --only ours,ternocl
moe_ab.exe --kdir kernels --t 2048 --iters 10 --only ours,ternocl
```

All four commands exited 0. Both implementations passed the fp64 output gate.
The T=1 check verified exact repacking for all 288 experts in each of the three
projections; zero mismatches. Passing the untransposed gate scales produced 0.7133
relative error against the fp64 reference and correctly failed the negative
control. The larger runs verified the selected expert weights; their fp64 output
check covers four tokens, while the direct A/B difference covers every token.

| Tokens | Our PTQ1_0 block | TernOCL int2 block | TernOCL / ours throughput |
|---:|---:|---:|---:|
| 1 | 621.7 us | 693.6 us | 0.896x |
| 8 | 4,481.2 us | 5,447.4 us | 0.823x |
| 512 | 39,295.1 us | 28,786.1 us | 1.365x |
| 2048 | 107,016.7 us | 43,618.3 us | 2.453x |

The harness currently labels its `153.6 GB/s` B390 reference as `%peak` even on
this VM. Its block bandwidths are useful, but those printed percentages are not.
Against this VM's 89.6 GB/s theoretical peak, T=1 is approximately 79% for ours
(70.8 GB/s) and 86% for TernOCL (77.1 GB/s); T=512 is 45% for ours (40.3 GB/s)
and 75% for TernOCL (66.9 GB/s). The formats read different bytes: 44.04 MB
versus 53.48 MB at T=1, and 1585.45 MB versus 1925.19 MB at T=512.

Full-model end-to-end A/B remains open. The GGUF frontend currently emits three
`GatherMatmulCompressed` expert projections with GLM's gate and up SwiGLU clamps.
The upstream TernOCL integration only selects a fused `MOECompressed` op, all-u2
expert weights and unclamped SwiGLU. Binary gate/up experts are u1 by default,
and the packed GGUF PTQ1_0 serving path can keep experts as raw blocks. A full-model
run must preserve those weight and activation contracts, show the TernOCL impl
was actually selected, and pass text/quality gates before claiming a model win.
