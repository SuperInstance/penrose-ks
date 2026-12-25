# penrose-ks

Pattern formation on a Penrose tiling: a lattice that never repeats, so no
Fourier transform does the work for you.

## Install

```sh
cargo add penrose-ks
```

or in Cargo.toml:

```toml
[dependencies]
penrose-ks = "0.2.1"
```

Latest release: **0.2.1** — [docs.rs](https://docs.rs/penrose-ks) · [source](https://github.com/SuperInstance/penrose-ks) · [version history](#version-history)

## Version history

| Version | Released | What changed |
|---|---|---|
| 0.2.1 | 2026-12-25 | Released 2026-12-25. |
| 0.2.0 | 2026-12-25 | Released 2026-12-25. |
| 0.1.0 | 2026-12-24 | Released 2026-12-24. |


The graph Laplacian of a Penrose P3 patch stands in for ∇², and the
Swift-Hohenberg equation

```text
∂u/∂t = εu − (q₀² + ∇²)²u − u³
```

is stepped on it with RK4.

The name stands for Kuramoto-Sivashinsky. **That equation is not implemented
yet**: its advection term u·∇u needs a gradient reconstruction on the graph.

## Use

```toml
[dependencies]
penrose-ks = { git = "https://github.com/SuperInstance/penrose-ks" }  # 0.2.0 is not on crates.io yet
```

```rust
use penrose_ks::SwiftHohenberg;

// radius 2 patch, ε = 0.3, default q0² (the average degree), seed 7
let mut sh = SwiftHohenberg::new(2, 0.3, None, 7);
sh.advance((100.0 / sh.dt) as usize);

assert!(sh.variance() > 0.02); // a pattern grew out of the noise
println!("variance {:.3}, energy {:.3}", sh.variance(), sh.laplacian_energy());
```

## What you get

- `PenroseGraph`: the largest connected piece of a cut-and-project patch, with
  `laplacian`, `bilaplacian`, `rayleigh_quotient` and a power-iteration
  `largest_eigenvalue`. The outer edge of the patch is ragged, so boundary
  vertices have fewer neighbours.
- `SwiftHohenberg`: `step`, `advance`, `u`, `l2_norm`, `variance`,
  `laplacian_energy`. The time step is chosen from the largest eigenvalue.

## Changes in 0.2.0

Version 0.1.0 (the one on crates.io) did not build a Penrose tiling: it took
the window from phi-lattice 0.5.2, which gave vertices of degree up to 10. It
also defaulted to q₀² = 0, which does not form a pattern, and seed 0 produced
no noise.

## License

MIT
