//! Unfolding: coordinates in the frame of a layer between two surfaces.

use boitata_core::Mesh;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{BlockModelError, Result, Surface};

/// What the third unfolded coordinate measures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum UnfoldMode {
    /// 0 on the footwall, 1 on the hanging wall.
    Proportional,
    /// Height above the footwall.
    Footwall,
    /// Height relative to the hanging wall, negative below it.
    Hangingwall,
}

/// Surface along which the first two unfolded coordinates are arc lengths.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Reference {
    Footwall,
    Hangingwall,
}

/// Maps points between real space and the frame of a layer bounded by a
/// footwall and a hanging wall surface. The third coordinate `w` places a
/// point between the surfaces, vertically; `u` and `v` are its easting and
/// northing, or, with a reference surface, arc lengths along that surface in
/// the x and y directions, measured from its south-west corner and offset so
/// that a flat surface keeps x and y.
#[derive(Clone, Serialize, Deserialize)]
#[serde(try_from = "Unchecked")]
pub struct Unfold {
    #[serde(skip)]
    footwall: Surface,
    #[serde(skip)]
    hangingwall: Surface,
    mode: UnfoldMode,
    #[serde(skip)]
    along: Option<ArcLength>,
    extrapolate: bool,
    reference: Option<Reference>,
    #[serde(rename = "footwall")]
    footwall_mesh: Wall,
    #[serde(rename = "hangingwall")]
    hangingwall_mesh: Wall,
}

/// The mesh a surface was built from.
#[derive(Clone, Serialize, Deserialize)]
struct Wall {
    vertices: Vec<[f64; 3]>,
    triangles: Vec<[u32; 3]>,
}

impl Wall {
    fn of(mesh: &Mesh) -> Self {
        Self {
            vertices: mesh.vertices().to_vec(),
            triangles: mesh.triangles().to_vec(),
        }
    }

    fn mesh(self) -> Result<Mesh> {
        Ok(Mesh::new(self.vertices, self.triangles)?)
    }
}

#[derive(Deserialize)]
struct Unchecked {
    mode: UnfoldMode,
    extrapolate: bool,
    reference: Option<Reference>,
    footwall: Wall,
    hangingwall: Wall,
}

impl TryFrom<Unchecked> for Unfold {
    type Error = BlockModelError;

    fn try_from(u: Unchecked) -> Result<Self> {
        let (f, h) = (u.footwall.mesh()?, u.hangingwall.mesh()?);
        Self::new(&f, &h, u.mode, u.reference, u.extrapolate)
    }
}

impl Unfold {
    pub fn new(
        footwall: &Mesh,
        hangingwall: &Mesh,
        mode: UnfoldMode,
        reference: Option<Reference>,
        extrapolate: bool,
    ) -> Result<Self> {
        let (footwall_mesh, hangingwall_mesh) = (Wall::of(footwall), Wall::of(hangingwall));
        let footwall = Surface::new(footwall)?;
        let hangingwall = Surface::new(hangingwall)?;
        let along = reference.map(|r| {
            ArcLength::new(match r {
                Reference::Footwall => &footwall,
                Reference::Hangingwall => &hangingwall,
            })
        });
        Ok(Self {
            footwall,
            hangingwall,
            mode,
            along,
            extrapolate,
            reference,
            footwall_mesh,
            hangingwall_mesh,
        })
    }

    /// Footwall and hanging wall elevations at `(x, y)`, when both cover it
    /// and the hanging wall is not below the footwall.
    fn walls(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        let f = self.footwall.elevation(x, y)?;
        let h = self.hangingwall.elevation(x, y)?;
        let open = h > f || (h == f && self.mode != UnfoldMode::Proportional);
        open.then_some((f, h))
    }

    /// `z` within the layer, or on its bounds up to rounding; any `z` when
    /// extrapolating.
    fn inside(&self, z: f64, f: f64, h: f64) -> Option<f64> {
        if self.extrapolate {
            return Some(z);
        }
        let tolerance = 1e-9 * f.abs().max(h.abs()).max(1.0);
        (z >= f - tolerance && z <= h + tolerance).then(|| z.clamp(f, h))
    }

    /// `(u, v, w)` of each point; NaN where the surfaces do not both cover
    /// it, the layer is pinched out or inverted, or, unless extrapolating, the
    /// point is outside the layer.
    pub fn transform(&self, points: &[[f64; 3]]) -> Vec<[f64; 3]> {
        points
            .par_iter()
            .map(|&[x, y, z]| {
                let Some((f, h)) = self.walls(x, y) else {
                    return [f64::NAN; 3];
                };
                let Some(z) = self.inside(z, f, h) else {
                    return [f64::NAN; 3];
                };
                let w = match self.mode {
                    UnfoldMode::Proportional => (z - f) / (h - f),
                    UnfoldMode::Footwall => z - f,
                    UnfoldMode::Hangingwall => z - h,
                };
                let [u, v] = self.along.as_ref().map_or([x, y], |a| a.at(x, y));
                [u, v, w]
            })
            .collect()
    }

    /// Real `(x, y, z)` of unfolded `(u, v, w)` points; NaN where
    /// [`transform`](Self::transform) would give NaN.
    pub fn inverse(&self, points: &[[f64; 3]]) -> Vec<[f64; 3]> {
        points
            .par_iter()
            .map(|&[u, v, w]| {
                let [x, y] = match &self.along {
                    Some(a) => a.solve(u, v),
                    None => [u, v],
                };
                let Some((f, h)) = self.walls(x, y) else {
                    return [f64::NAN; 3];
                };
                let z = match self.mode {
                    UnfoldMode::Proportional => f + w * (h - f),
                    UnfoldMode::Footwall => f + w,
                    UnfoldMode::Hangingwall => h + w,
                };
                match self.inside(z, f, h) {
                    Some(z) => [x, y, z],
                    None => [f64::NAN; 3],
                }
            })
            .collect()
    }
}

/// Arc lengths along a surface tabulated on a plan grid: `u` accumulates
/// along each row in x, `v` along each column in y. A step with a corner off
/// the surface counts its plan length.
#[derive(Clone)]
struct ArcLength {
    lo: [f64; 2],
    step: [f64; 2],
    n: [usize; 2],
    u: Vec<f64>,
    v: Vec<f64>,
}

impl ArcLength {
    fn new(surface: &Surface) -> Self {
        let (lo, hi) = surface.bounds();
        let n = surface.resolution().map(|s| (2 * s + 1).clamp(2, 4097));
        let step = [0, 1].map(|a| (hi[a] - lo[a]) / (n[a] - 1) as f64);
        let at = |i: usize, j: usize| {
            let (x, y) = (lo[0] + i as f64 * step[0], lo[1] + j as f64 * step[1]);
            surface.elevation(x, y)
        };
        let z: Vec<Option<f64>> = (0..n[1])
            .into_par_iter()
            .flat_map_iter(|j| (0..n[0]).map(move |i| at(i, j)))
            .collect();
        let length = |a: Option<f64>, b: Option<f64>, d: f64| match (a, b) {
            (Some(a), Some(b)) => d.hypot(b - a),
            _ => d,
        };
        let u: Vec<f64> = (0..n[1])
            .into_par_iter()
            .flat_map_iter(|j| {
                let row = &z[j * n[0]..(j + 1) * n[0]];
                std::iter::once(lo[0]).chain(row.windows(2).scan(lo[0], |s, p| {
                    *s += length(p[0], p[1], step[0]);
                    Some(*s)
                }))
            })
            .collect();
        let columns: Vec<Vec<f64>> = (0..n[0])
            .into_par_iter()
            .map(|i| {
                let mut s = lo[1];
                let mut column = vec![s];
                for j in 1..n[1] {
                    s += length(z[(j - 1) * n[0] + i], z[j * n[0] + i], step[1]);
                    column.push(s);
                }
                column
            })
            .collect();
        let v = (0..n[1] * n[0])
            .map(|k| columns[k % n[0]][k / n[0]])
            .collect();
        Self {
            lo: [lo[0], lo[1]],
            step,
            n,
            u,
            v,
        }
    }

    /// Cell index, fraction in the cell, plan-distance offset past the table,
    /// and the derivatives of the fraction and of that offset.
    fn locate(&self, p: f64, axis: usize) -> (usize, f64, f64, f64, f64) {
        let step = self.step[axis];
        if step <= 0.0 || !step.is_finite() {
            return (0, 0.0, 0.0, 0.0, 0.0);
        }
        let t = (p - self.lo[axis]) / step;
        let last = (self.n[axis] - 1) as f64;
        if t < 0.0 {
            (0, 0.0, t * step, 0.0, 1.0)
        } else if t > last {
            (self.n[axis] - 2, 1.0, (t - last) * step, 0.0, 1.0)
        } else {
            let i = (t.floor() as usize).min(self.n[axis] - 2);
            (i, t - i as f64, 0.0, 1.0 / step, 0.0)
        }
    }

    /// Bilinear `(u, v)` and its Jacobian. Beyond the table the arc lengths
    /// grow with plan distance and the bilinear part stays on the boundary cell.
    fn field(&self, x: f64, y: f64) -> ([f64; 2], [[f64; 2]; 2]) {
        if x.is_nan() || y.is_nan() {
            return ([f64::NAN; 2], [[f64::NAN; 2]; 2]);
        }
        let (i, fx, ex, dfx, dex) = self.locate(x, 0);
        let (j, fy, ey, dfy, dey) = self.locate(y, 1);
        let sample = |t: &[f64]| {
            let k = j * self.n[0] + i;
            let (a, b) = (t[k], t[k + 1]);
            let (c, d) = (t[k + self.n[0]], t[k + self.n[0] + 1]);
            let value = (a * (1.0 - fx) + b * fx) * (1.0 - fy) + (c * (1.0 - fx) + d * fx) * fy;
            let dx = ((b - a) * (1.0 - fy) + (d - c) * fy) * dfx;
            let dy = ((c - a) * (1.0 - fx) + (d - b) * fx) * dfy;
            (value, dx, dy)
        };
        let (u, ux, uy) = sample(&self.u);
        let (v, vx, vy) = sample(&self.v);
        ([u + ex, v + ey], [[ux + dex, uy], [vx, vy + dey]])
    }

    /// Bilinear `(u, v)` at `(x, y)`; beyond the table the arc lengths grow
    /// with plan distance.
    fn at(&self, x: f64, y: f64) -> [f64; 2] {
        self.field(x, y).0
    }

    /// `(x, y)` where the arc lengths are `(u, v)`, by Newton on the full
    /// arc-length Jacobian; NaN without convergence.
    fn solve(&self, u: f64, v: f64) -> [f64; 2] {
        if !(u.is_finite() && v.is_finite()) {
            return [f64::NAN; 2];
        }
        let scale = u.abs().max(v.abs()).max(1.0);
        let [mut x, mut y] = [u, v];
        for _ in 0..100 {
            let ([a, b], [[ux, uy], [vx, vy]]) = self.field(x, y);
            let (ru, rv) = (u - a, v - b);
            if ru.abs().max(rv.abs()) <= 1e-12 * scale {
                return [x, y];
            }
            let det = ux * vy - uy * vx;
            let norm = ux.abs() + uy.abs() + vx.abs() + vy.abs();
            if !(det.is_finite() && norm.is_finite()) || det.abs() <= 1e-14 * norm.max(1.0) {
                break;
            }
            let mut dx = (vy * ru - uy * rv) / det;
            let mut dy = (ux * rv - vx * ru) / det;
            if !(dx.is_finite() && dy.is_finite()) {
                break;
            }
            let residual = ru * ru + rv * rv;
            let mut improved = false;
            for _ in 0..20 {
                let [na, nb] = self.at(x + dx, y + dy);
                let (nru, nrv) = (u - na, v - nb);
                if nru.is_finite()
                    && nrv.is_finite()
                    && nru * nru + nrv * nrv <= residual * (1.0 + 1e-12)
                {
                    improved = true;
                    break;
                }
                dx *= 0.5;
                dy *= 0.5;
            }
            if !improved {
                break;
            }
            x += dx;
            y += dy;
        }
        [f64::NAN; 2]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Surface over `n x n` nodes at `spacing` with elevation `z(x, y)`.
    fn surface(n: usize, spacing: f64, z: impl Fn(f64, f64) -> f64) -> Mesh {
        let mut vertices = vec![];
        for j in 0..n {
            for i in 0..n {
                let (x, y) = (i as f64 * spacing, j as f64 * spacing);
                vertices.push([x, y, z(x, y)]);
            }
        }
        let node = |i: usize, j: usize| (j * n + i) as u32;
        let mut triangles = vec![];
        for j in 1..n {
            for i in 1..n {
                let [a, b, c, d] = [
                    node(i - 1, j - 1),
                    node(i, j - 1),
                    node(i, j),
                    node(i - 1, j),
                ];
                triangles.extend([[a, b, c], [a, c, d]]);
            }
        }
        Mesh::new(vertices, triangles).unwrap()
    }

    fn fold(x: f64, _: f64) -> f64 {
        20.0 * (x / 30.0).sin()
    }

    #[test]
    fn flat_layer_is_z_over_thickness() {
        let unfold = Unfold::new(
            &surface(11, 10.0, |_, _| 0.0),
            &surface(11, 10.0, |_, _| 10.0),
            UnfoldMode::Proportional,
            None,
            false,
        )
        .unwrap();
        let points: Vec<[f64; 3]> = (0..=40)
            .map(|k| [k as f64 * 2.5, 100.0 - k as f64 * 2.5, k as f64 / 4.0])
            .collect();
        let close = |a: [f64; 3], b: [f64; 3]| (0..3).all(|k| (a[k] - b[k]).abs() < 1e-12);
        for (p, q) in points.iter().zip(unfold.transform(&points)) {
            assert!(close(q, [p[0], p[1], p[2] / 10.0]), "{p:?} {q:?}");
        }
        let back = unfold.inverse(&unfold.transform(&points));
        assert!(points.iter().zip(back).all(|(p, q)| close(*p, q)));
        let outside =
            unfold.transform(&[[50.0, 50.0, 10.5], [50.0, 50.0, -0.5], [101.0, 5.0, 5.0]]);
        assert!(outside.iter().flatten().all(|w| w.is_nan()));
    }

    #[test]
    fn folded_walls_are_zero_and_one() {
        let footwall = surface(61, 5.0, fold);
        let hangingwall = surface(61, 5.0, |x, y| fold(x, y) + 8.0 + x / 50.0);
        let unfold = Unfold::new(
            &footwall,
            &hangingwall,
            UnfoldMode::Proportional,
            Some(Reference::Footwall),
            false,
        )
        .unwrap();
        let on = |wall: &Mesh| unfold.transform(wall.vertices());
        assert!(on(&footwall).iter().all(|p| p[2] == 0.0));
        assert!(on(&hangingwall).iter().all(|p| p[2] == 1.0));
        let heights = Unfold::new(&footwall, &hangingwall, UnfoldMode::Footwall, None, false)
            .unwrap()
            .transform(hangingwall.vertices());
        for (p, q) in hangingwall.vertices().iter().zip(heights) {
            assert!((q[2] - 8.0 - p[0] / 50.0).abs() < 1e-9);
        }
        let outside = Unfold::new(&footwall, &hangingwall, UnfoldMode::Footwall, None, true)
            .unwrap()
            .transform(&[[100.0, 100.0, fold(100.0, 0.0) - 3.0]]);
        assert!((outside[0][2] + 3.0).abs() < 1e-9);
    }

    #[test]
    fn arc_length_along_a_cylindrical_fold() {
        let footwall = surface(61, 5.0, fold);
        let hangingwall = surface(61, 5.0, |x, y| fold(x, y) + 10.0);
        let unfold = Unfold::new(
            &footwall,
            &hangingwall,
            UnfoldMode::Footwall,
            Some(Reference::Footwall),
            false,
        )
        .unwrap();
        // Polyline length of the footwall between x = 0 and each node.
        let mut length = 0.0;
        for i in 1..=60 {
            let (a, b) = ((i - 1) as f64 * 5.0, i as f64 * 5.0);
            length += 5.0f64.hypot(fold(b, 0.0) - fold(a, 0.0));
            let p = unfold.transform(&[[b, 150.0, fold(b, 0.0) + 4.0]])[0];
            assert!((p[0] - length).abs() < 1e-3 * length, "{} {length}", p[0]);
            assert!((p[1] - 150.0).abs() < 1e-9 && (p[2] - 4.0).abs() < 1e-9);
        }
        let points: Vec<[f64; 3]> = (0..200)
            .map(|k| {
                let (x, y) = (k as f64 * 1.49, (k * 7 % 300) as f64);
                [x, y, fold(x, y) + 0.5 + (k % 9) as f64]
            })
            .collect();
        let back = unfold.inverse(&unfold.transform(&points));
        for (p, q) in points.iter().zip(back) {
            assert!((0..3).all(|a| (p[a] - q[a]).abs() < 1e-6), "{p:?} {q:?}");
        }
    }

    #[test]
    fn json_round_trip_is_bit_identical() {
        let footwall = surface(21, 5.0, fold);
        let hangingwall = surface(21, 5.0, |x, y| fold(x, y) + 9.0 + y / 30.0);
        let unfold = Unfold::new(
            &footwall,
            &hangingwall,
            UnfoldMode::Hangingwall,
            Some(Reference::Footwall),
            true,
        )
        .unwrap();
        let text = serde_json::to_string(&unfold).unwrap();
        let back: Unfold = serde_json::from_str(&text).unwrap();
        assert_eq!(serde_json::to_string(&back).unwrap(), text);
        let points: Vec<[f64; 3]> = (0..300)
            .map(|k| {
                let (x, y) = ((k % 23) as f64 * 4.3, (k / 23) as f64 * 7.1);
                [x, y, fold(x, y) + (k % 11) as f64]
            })
            .collect();
        let bits = |u: &Unfold| {
            let t = u.transform(&points);
            [u.inverse(&t), t]
                .concat()
                .into_iter()
                .flatten()
                .map(f64::to_bits)
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(&back), bits(&unfold));
        let empty = text.replacen(r#""triangles":[["#, r#""triangles":[],"x":[["#, 1);
        assert!(serde_json::from_str::<Unfold>(&empty).is_err());
    }

    #[test]
    fn inverse_of_a_nonseparable_fold_round_trips() {
        // z = 0.005 xy couples the arc-length axes. A diagonal Newton step,
        // dropping du/dy and dv/dx, runs away to NaN.
        let z = |x: f64, y: f64| 0.005 * x * y;
        let footwall = surface(21, 5.0, z);
        let hangingwall = surface(21, 5.0, |x, y| z(x, y) + 10.0);
        let unfold = Unfold::new(
            &footwall,
            &hangingwall,
            UnfoldMode::Proportional,
            Some(Reference::Footwall),
            false,
        )
        .unwrap();
        let points: Vec<[f64; 3]> = [20.0, 50.0, 80.0, 95.0]
            .into_iter()
            .flat_map(|x| [20.0, 50.0, 95.0].map(|y| [x, y, z(x, y) + 5.0]))
            .collect();
        let back = unfold.inverse(&unfold.transform(&points));
        for (p, q) in points.iter().zip(back) {
            assert!(
                q.iter().all(|v| v.is_finite()) && (0..3).all(|a| (p[a] - q[a]).abs() < 1e-4),
                "{p:?} {q:?}"
            );
        }
    }

    #[test]
    fn same_on_one_and_eight_threads() {
        let footwall = surface(41, 5.0, |x, y| fold(x, y) + y / 20.0);
        let hangingwall = surface(41, 5.0, |x, y| fold(x, y) + 12.0 - y / 40.0);
        let points: Vec<[f64; 3]> = (0..5000)
            .map(|k| {
                let (x, y) = ((k % 71) as f64 * 2.8, (k / 71) as f64 * 2.8);
                [x, y, fold(x, y) + (k % 13) as f64]
            })
            .collect();
        let run = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let unfold = Unfold::new(
                        &footwall,
                        &hangingwall,
                        UnfoldMode::Proportional,
                        Some(Reference::Hangingwall),
                        false,
                    )
                    .unwrap();
                    let t = unfold.transform(&points);
                    let back = unfold.inverse(&t);
                    [t, back]
                        .concat()
                        .into_iter()
                        .flatten()
                        .map(f64::to_bits)
                        .collect::<Vec<_>>()
                })
        };
        assert_eq!(run(1), run(8));
    }
}
