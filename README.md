# qn-dmrg-contraction

The density-matrix renormalization group, or DMRG, approximates quantum states with networks of tensors. Conserved quantities such as particle number split those tensors into many dense blocks of different sizes. Applying an operator then becomes a sequence of small matrix multiplications, one for each compatible set of symmetry sectors.

The proposed optimization was to consolidate tiny-block launches in a persistent CUDA kernel while leaving large blocks to cuBLAS. This repository tests whether the block statistics leave enough work for that kernel to matter.

**For the measured profiles, they do not.** The project stopped before building the persistent kernel. What remains is a deterministic sector-profile generator, a dense reference contraction, a per-block cuBLAS baseline, and the measurements that rejected the proposed optimization.

## Why the idea stopped

On the one-dimensional single-band profiles, a few large blocks dominate arithmetic:

- For the `t-J L=64` profile at `chi>=512`, the top eight blocks carry at least `96%` of contraction FLOPs while blocks with `max(m,k,n)<64` account for at most `3%` of wall time.
- The half-filled Hubbard profile crosses the same boundary at `chi>=256`.
- Even on the cylinder and two-orbital profiles with more sectors, the tiny-block tail falls to at most `8%` of full matrix-vector wall time by `chi=512`.

A tail-only kernel cannot deliver the required `2x` speedup on the full operation when its addressable share is that small. Building it would optimize the wrong part of the workload. The decision rule, sector histograms, and timing tables are preserved in [DESIGN.md](DESIGN.md).

## What was validated

The block-packed representation and per-block cuBLAS path were compared with a dense reference contraction at `chi=32..256` across the `t-J`, Hubbard, cylinder, and two-orbital presets. The worst Frobenius-norm difference was **`5.6e-14`**, against tolerances near `1e-9`. CTest has seven correctness targets.

At `chi=1000`, the generator produced 25 sectors and 105 matched triples for `t-J L=64`, 37/157 for `t-J L=256`, 15/59 for half-filled Hubbard, and 101/461 for the width-four cylinder. The exact `2*m*k*n` cost model showed less extreme concentration than the original cubic proxy, but the measured wall-time conclusion still closed the proposed kernel.

This is a contraction workload with DMRG-shaped block structures. It is not a DMRG implementation: there are no ground states, sweeps, or physical-observable accuracy claims.

## Build and test

Requires CMake, a CUDA toolchain, and cuBLAS.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

`src/qnd_ref.cu` runs the dense-reference comparison. `src/qnd_gate1.cu` measures sector costs and the head/tail wall-time split. The generator and packed schedule live in `include/qnd/profile.hpp`.

[DESIGN.md](DESIGN.md) contains the tensor layout, sector combinatorics, proposed fusion boundary, complete measured outcome, and the reasons no fused kernel was built.
