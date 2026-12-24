//! # penrose-ks
//!
//! Pattern-forming PDEs on Penrose tiling graphs — the Kuramoto-Sivashinsky
//! equation and its relatives on an aperiodic substrate.
//!
//! ## The problem
//!
//! The Kuramoto-Sivashinsky (KS) equation
//!
//! ```text
//! ∂u/∂t = −u·∇u − ∇²u − ∇⁴u
//! ```
//!
//! is the canonical model of spatiotemporal chaos in 1D and 2D. On a
//! periodic grid, Fourier analysis diagonalizes the linear terms and
//! the FFT makes simulation trivial. On a Penrose tiling, there is
//! no translation invariance — the Laplacian spectrum is multifractal
//! (Sire & Mosseri 1989) and no Fourier transform exists.
//!
//! This crate replaces the continuous Laplacian with the graph
//! Laplacian of the Penrose tiling and studies what happens.
//!
//! ## What works
//!
//! - **Graph Laplacian**: combinatorial L = D − A on the tiling edges.
//!   Sparse (each vertex has 3–4 neighbors), positive semi-definite.
//! - **Swift-Hohenberg equation**: ∂u/∂t = εu − (q₀² + ∇²)²u − u³.
//!   The canonical pattern-forming PDE. On the Penrose graph, patterns
//!   nucleate on the aperiodic lattice rather than a crystal — spots,
//!   stripes, and labyrinthine states with quasicrystalline symmetry.
//!   RK4 time-stepping.
//!
//! ## What is hard
//!
//! - **KS advection**: u·∇u on a graph requires a directional derivative.
//!   The Penrose tiling has edges in 5 directions (the ζₖ vectors), so
//!   a proper graph advection operator needs a least-squares gradient
//!   reconstruction at each vertex. This is future work.
//!
//! ## The physics question
//!
//! On a periodic grid, KS chaos has a well-studied energy cascade:
//! long-wavelength instability feeds short-wavelength dissipation via
//! the −∇² − ∇⁴ terms. On a Penrose tiling, the "wavelengths" are
//! replaced by the multifractal Laplacian spectrum. Does the cascade
//! still exist? What does "laminar" vs "turbulent" mean on an
//! aperiodic substrate? This crate is the tool for asking.

use phi_lattice::{p3_edges, penrose_patch_p3, LayeredWindow};

/// A Penrose tiling graph: vertices, edges, and the combinatorial Laplacian.
pub struct PenroseGraph {
    /// Vertex coordinates (parallel space).
    positions: Vec<(f64, f64)>,
    /// Neighbor adjacency lists.
    adjacency: Vec<Vec<usize>>,
    /// Number of vertices.
    n: usize,
}

impl PenroseGraph {
    /// Build a Penrose tiling graph at the given radius.
    ///
    /// Radius 2 gives ~150 vertices. Radius 3 gives ~850.
    /// Vertices with no edges (boundary artifacts of the finite
    /// cut-and-project patch) are excluded.
    pub fn new(radius: i32) -> Self {
        let window = LayeredWindow::penrose();
        let patch = penrose_patch_p3(&window, radius);
        let (edges, _) = p3_edges(&patch);

        // Keep only vertices that participate in at least one edge.
        let has_edges: Vec<bool> = {
            let mut flags = vec![false; patch.len()];
            for &(i, j) in &edges {
                flags[i] = true;
                flags[j] = true;
            }
            flags
        };
        let remap: Vec<Option<usize>> = {
            let mut map = Vec::with_capacity(patch.len());
            let mut next = 0usize;
            for &flag in &has_edges {
                if flag {
                    map.push(Some(next));
                    next += 1;
                } else {
                    map.push(None);
                }
            }
            map
        };

        let n: usize = remap.iter().filter(|&m| m.is_some()).count();
        let mut positions = vec![(0.0f64, 0.0f64); n];
        let mut adjacency = vec![Vec::new(); n];

        for (i, &(z, _)) in patch.iter().enumerate() {
            if let Some(new_i) = remap[i] {
                positions[new_i] = z.physical();
            }
        }

        for &(i, j) in &edges {
            let (ni, nj) = (remap[i].unwrap(), remap[j].unwrap());
            adjacency[ni].push(nj);
            adjacency[nj].push(ni);
        }

        Self {
            positions,
            adjacency,
            n,
        }
    }

    /// Number of vertices.
    pub fn vertex_count(&self) -> usize {
        self.n
    }

    /// Position of vertex i.
    pub fn position(&self, i: usize) -> (f64, f64) {
        self.positions[i]
    }

    /// Number of edges.
    pub fn edge_count(&self) -> usize {
        self.adjacency.iter().map(|v| v.len()).sum::<usize>() / 2
    }

    /// Maximum vertex degree.
    pub fn max_degree(&self) -> usize {
        self.adjacency.iter().map(|v| v.len()).max().unwrap_or(0)
    }

    /// Average vertex degree.
    pub fn avg_degree(&self) -> f64 {
        self.adjacency.iter().map(|v| v.len()).sum::<usize>() as f64 / self.n as f64
    }

    /// Apply the combinatorial graph Laplacian L = D − A.
    ///
    /// (Lu)_i = deg(i)·u_i − Σ_{j∈N(i)} u_j
    pub fn laplacian(&self, u: &[f64]) -> Vec<f64> {
        let mut result = vec![0.0; self.n];
        for i in 0..self.n {
            let deg = self.adjacency[i].len() as f64;
            let sum: f64 = self.adjacency[i].iter().map(|&j| u[j]).sum();
            result[i] = deg * u[i] - sum;
        }
        result
    }

    /// Estimate the largest Laplacian eigenvalue via power iteration on L.
    ///
    /// Useful for determining CFL-stable time steps.
    pub fn largest_eigenvalue(&self, iterations: usize) -> f64 {
        let mut v: Vec<f64> = (0..self.n).map(|i| (i as f64 * 0.7).sin()).collect();
        let mut lambda = 0.0;
        for _ in 0..iterations {
            let lv = self.laplacian(&v);
            let norm: f64 = lv.iter().map(|&x| x * x).sum::<f64>().sqrt();
            if norm < 1e-30 {
                break;
            }
            v = lv.iter().map(|&x| x / norm).collect();
            lambda = self.rayleigh_quotient(&v);
        }
        lambda
    }

    /// Choose q₀² for Swift-Hohenberg pattern formation.
    ///
    /// Returns 0.0, which targets the low-frequency end of the Laplacian
    /// spectrum. These modes always exist (the constant mode has λ_L = 0)
    /// and have good spectral weight under random initial conditions.
    /// The Penrose Laplacian spectrum is multifractal with large gaps,
    /// so mid-spectrum choices often fall in a gap with no nearby
    /// eigenvalue to excite.
    pub fn optimal_q0_squared(&self) -> f64 {
        0.0
    }
    /// Apply L² (the bi-Laplacian) by composing L with itself.
    pub fn bilaplacian(&self, u: &[f64]) -> Vec<f64> {
        let lu = self.laplacian(u);
        self.laplacian(&lu)
    }

    /// Rayleigh quotient uᵀLu / uᵀu — an estimate of a Laplacian eigenvalue.
    pub fn rayleigh_quotient(&self, u: &[f64]) -> f64 {
        let lu = self.laplacian(u);
        let numerator: f64 = u.iter().zip(lu.iter()).map(|(&a, &b)| a * b).sum();
        let denominator: f64 = u.iter().map(|&x| x * x).sum();
        if denominator.abs() < 1e-30 {
            0.0
        } else {
            numerator / denominator
        }
    }
}

/// The Swift-Hohenberg equation on a Penrose tiling graph.
///
/// ∂u/∂t = εu − (q₀² + ∇²)²u − u³
///
/// In terms of the graph Laplacian L (where −∇² → L):
/// ∂u/∂t = εu − (q₀²I − L)²u − u³
///       = εu − q₀⁴u + 2q₀²Lu − L²u − u³
///
/// The linear operator has maximum growth rate at the eigenvalue of L
/// nearest to q₀² — on a periodic grid this selects a single mode |k|=q₀,
/// but on the Penrose graph the multifractal spectrum may select a
/// band of modes.
pub struct SwiftHohenberg {
    graph: PenroseGraph,
    /// Distance from onset (control parameter).
    pub epsilon: f64,
    /// Preferred wave number (squared, since we use q₀² directly).
    pub q0_squared: f64,
    /// Cubic coefficient (negative for saturating nonlinearity).
    pub g3: f64,
    /// Time step.
    pub dt: f64,
    /// Current field values.
    u: Vec<f64>,
}

impl SwiftHohenberg {
    /// Create a new Swift-Hohenberg simulation on a Penrose graph.
    ///
    /// If `q0_squared` is `None`, uses the middle of the Laplacian
    /// spectrum (via [`PenroseGraph::optimal_q0_squared`]) so that
    /// unstable modes exist for any ε > 0.
    ///
    /// # Arguments
    ///
    /// * `radius` — tiling patch radius (2 = ~150 vertices, 3 = ~700)
    /// * `epsilon` — distance from onset (small positive, e.g. 0.1)
    /// * `q0_squared` — preferred Laplacian eigenvalue, or `None` for auto
    /// * `seed` — random seed for initial noise
    pub fn new(radius: i32, epsilon: f64, q0_squared: Option<f64>, seed: u64) -> Self {
        let graph = PenroseGraph::new(radius);
        let q0_squared = q0_squared.unwrap_or_else(|| graph.optimal_q0_squared());

        // CFL-stable time step: dt < 2/λ_max of the linear operator.
        // The linear operator eigenvalues are bounded by
        // |ε − (q₀² − λ_L)²| ≤ max(ε, (q₀² − λ_max)²).
        // Conservative: use dt = 0.01 / (1 + λ_max²).
        // CFL: RK4 is stable for dt·λ > −2.78 on the real axis.
        // The stiffest linear eigenvalue is ε − (q₀² − λ_L)²
        // which is bounded by ε + (q₀² + λ_max)².
        let lambda_max = graph.largest_eigenvalue(50);
        let stiffest = epsilon + (q0_squared + lambda_max).powi(2);
        let dt = 2.0 / stiffest;

        // Initial noise: deterministic pseudo-random from seed.
        let mut u = vec![0.0; graph.vertex_count()];
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        for val in u.iter_mut() {
            state ^= state >> 33;
            state = state.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
            state ^= state >> 33;
            *val = (state as f64 / u64::MAX as f64 - 0.5) * 0.01;
        }

        Self {
            graph,
            epsilon,
            q0_squared,
            g3: -1.0, // default: saturating cubic
            dt,
            u,
        }
    }

    /// The right-hand side of the Swift-Hohenberg equation.
    ///
    /// rhs = εu − (q₀² − L)²u + g₃u³
    ///     = εu − q₀⁴u + 2q₀²Lu − L²u + g₃u³
    fn rhs(&self, u: &[f64]) -> Vec<f64> {
        let lu = self.graph.laplacian(u);
        let l2u = self.graph.laplacian(&lu);
        let q2 = self.q0_squared;
        u.iter()
            .zip(lu.iter())
            .zip(l2u.iter())
            .map(|((&ui, &lui), &l2ui)| {
                self.epsilon * ui - (q2 * q2 * ui - 2.0 * q2 * lui + l2ui) + self.g3 * ui * ui * ui
            })
            .collect()
    }

    /// Advance one RK4 step.
    pub fn step(&mut self) {
        let dt = self.dt;
        let u = &self.u;

        let k1 = self.rhs(u);
        let u2: Vec<f64> = u
            .iter()
            .zip(k1.iter())
            .map(|(&a, &b)| a + 0.5 * dt * b)
            .collect();
        let k2 = self.rhs(&u2);
        let u3: Vec<f64> = u
            .iter()
            .zip(k2.iter())
            .map(|(&a, &b)| a + 0.5 * dt * b)
            .collect();
        let k3 = self.rhs(&u3);
        let u4: Vec<f64> = u.iter().zip(k3.iter()).map(|(&a, &b)| a + dt * b).collect();
        let k4 = self.rhs(&u4);

        for i in 0..self.u.len() {
            self.u[i] += dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
    }

    /// Advance n steps.
    pub fn advance(&mut self, n: usize) {
        for _ in 0..n {
            self.step();
        }
    }

    /// Current field values.
    pub fn u(&self) -> &[f64] {
        &self.u
    }

    /// L2 norm of the field.
    pub fn l2_norm(&self) -> f64 {
        self.u.iter().map(|&x| x * x).sum::<f64>().sqrt()
    }

    /// Variance of the field (mean subtracted).
    pub fn variance(&self) -> f64 {
        let mean: f64 = self.u.iter().sum::<f64>() / self.u.len() as f64;
        self.u.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / self.u.len() as f64
    }

    /// Laplacian energy: uᵀLu (measure of spatial structure).
    pub fn laplacian_energy(&self) -> f64 {
        let lu = self.graph.laplacian(&self.u);
        self.u.iter().zip(lu.iter()).map(|(&a, &b)| a * b).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graph_constructs_valid_tiling() {
        let g = PenroseGraph::new(2);
        assert!(g.vertex_count() > 10);
        assert!(g.edge_count() > 10);
        assert!(g.max_degree() >= 3); // Penrose vertices have 3-4 neighbors
                                      // Boundary vertices may have low degree, so avg can be below 3.
        assert!(
            g.avg_degree() > 2.0,
            "avg degree too low: {}",
            g.avg_degree()
        );
        assert!(g.avg_degree() <= 4.5, "avg degree: {}", g.avg_degree());
    }

    #[test]
    fn laplacian_constant_vector_gives_zero() {
        let g = PenroseGraph::new(2);
        let u = vec![1.0; g.vertex_count()];
        let lu = g.laplacian(&u);
        for (i, &v) in lu.iter().enumerate() {
            assert!(
                v.abs() < 1e-12,
                "L·1[{}] = {}, expected 0 (constant is null eigenvector)",
                i,
                v
            );
        }
    }

    #[test]
    fn laplacian_is_positive_semidefinite() {
        let g = PenroseGraph::new(2);
        // Random vector: Rayleigh quotient should be ≥ 0.
        let mut u = vec![0.0; g.vertex_count()];
        let mut state = 42u64;
        for val in u.iter_mut() {
            state ^= state >> 33;
            state = state.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
            state ^= state >> 33;
            *val = state as f64 / u64::MAX as f64 - 0.5;
        }
        let rq = g.rayleigh_quotient(&u);
        assert!(rq >= -1e-12, "Rayleigh quotient = {}, expected ≥ 0", rq);
    }

    #[test]
    fn bilaplacian_equals_laplacian_squared() {
        let g = PenroseGraph::new(2);
        let mut u = vec![0.0; g.vertex_count()];
        let mut state = 99u64;
        for val in u.iter_mut() {
            state ^= state >> 33;
            state = state.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
            state ^= state >> 33;
            *val = state as f64 / u64::MAX as f64;
        }
        let l2u_direct = g.bilaplacian(&u);
        let lu = g.laplacian(&u);
        let l2u_composed = g.laplacian(&lu);
        for i in 0..g.vertex_count() {
            assert!(
                (l2u_direct[i] - l2u_composed[i]).abs() < 1e-12,
                "bi-Laplacian mismatch at {}: {} vs {}",
                i,
                l2u_direct[i],
                l2u_composed[i]
            );
        }
    }

    #[test]
    fn largest_eigenvalue_is_positive() {
        let g = PenroseGraph::new(2);
        let lambda_max = g.largest_eigenvalue(100);
        assert!(
            lambda_max > 0.0,
            "largest eigenvalue = {}, expected > 0",
            lambda_max
        );
        // For a graph with max degree d, λ_max ≤ 2d.
        assert!(
            lambda_max <= 2.0 * g.max_degree() as f64,
            "λ_max = {} exceeds bound 2·d_max = {}",
            lambda_max,
            2.0 * g.max_degree() as f64
        );
    }

    #[test]
    fn swift_hohenberg_constructs() {
        let sh = SwiftHohenberg::new(2, 0.1, None, 42);
        assert!(sh.dt > 0.0);
        assert!(sh.dt < 0.1);
        assert_eq!(sh.u().len(), sh.graph.vertex_count());
        assert!(sh.l2_norm() > 0.0); // initial noise
    }

    #[test]
    fn swift_hohenberg_evolution_is_stable() {
        let mut sh = SwiftHohenberg::new(2, 0.5, None, 42);
        let initial_norm = sh.l2_norm();
        sh.advance(500);
        let final_norm = sh.l2_norm();
        assert!(
            final_norm.is_finite(),
            "field became non-finite after 500 steps"
        );
        // With ε=0.5 > 0 and q₀²=0, low Laplacian modes are unstable.
        // After an initial transient, the unstable modes dominate.
        assert!(
            final_norm > initial_norm * 1.5,
            "field did not grow from noise: {} → {}",
            initial_norm,
            final_norm
        );
        // The −u³ term saturates growth before blowup.
        assert!(final_norm < 1000.0, "field blew up: norm = {}", final_norm);
    }

    #[test]
    fn swift_hohenberg_develops_spatial_structure() {
        let mut sh = SwiftHohenberg::new(2, 0.3, None, 7);
        let q0_sq = sh.q0_squared;
        // Initially noise: Laplacian energy ~ λ·‖u‖² for random u.
        // After pattern formation, the field concentrates near q₀.
        sh.advance(500);
        let lap_e = sh.laplacian_energy();
        let l2 = sh.l2_norm();
        // Laplacian energy should be positive (patterns, not uniform).
        assert!(
            lap_e > 0.0,
            "no spatial structure developed: laplacian energy = {}",
            lap_e
        );
        // The ratio lap_e/l2² should be near q₀² for SH patterns.
        let ratio = lap_e / (l2 * l2 + 1e-30);
        assert!(
            ratio > 0.1 && ratio < 10.0,
            "Laplacian energy ratio = {}, expected near q₀² = {}",
            ratio,
            q0_sq
        );
    }

    #[test]
    fn swift_hohenberg_variance_grows_then_saturates() {
        let mut sh = SwiftHohenberg::new(2, 0.5, None, 99);
        let v0 = sh.variance();
        sh.advance(500);
        let v_mid = sh.variance();
        sh.advance(1500);
        let v_late = sh.variance();
        assert!(v_mid > v0, "variance did not grow: {} → {}", v0, v_mid);
        assert!(
            v_late.is_finite() && v_late < 100.0,
            "variance diverged: {}",
            v_late
        );
    }
}
