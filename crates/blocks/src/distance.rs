//! Distance from points (e.g. drillhole composites) to a triangle mesh or a 2-D
//! polygon.
//!
//! Complements the point-in-solid test ([`is_inside`](crate::is_inside)) with metric
//! proximity: how far a sample or block center is from a wireframe surface /
//! solid, or from a domain outline. Useful for domain-margin flags, halo
//! selection, and distance-to-vein attributes.
//!
//! - Mesh distance uses the exact closest-point-on-triangle test (Ericson,
//!   *Real-Time Collision Detection*), minimized over all triangles.
//! - Signed distance is negative inside the solid (via the winding number).
//! - Polygon distance is the planar distance to the closed ring, signed
//!   negative inside (even-odd rule).
//! - Vertical distance to an open surface (topography) looks triangles up on a
//!   plan-view grid and interpolates the surface elevation under each point.

use crate::{Aabb, BlockModelError, Result};
use boitata_core::Mesh;
use nalgebra::Vector3;
use rayon::prelude::*;

fn v(p: &(f64, f64, f64)) -> Vector3<f64> {
    Vector3::new(p.0, p.1, p.2)
}

/// Squared distance from point `p` to triangle `abc` (Ericson's region test).
fn point_triangle_dist2(p: Vector3<f64>, a: Vector3<f64>, b: Vector3<f64>, c: Vector3<f64>) -> f64 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(&ap);
    let d2 = ac.dot(&ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return ap.norm_squared(); // vertex A
    }
    let bp = p - b;
    let d3 = ab.dot(&bp);
    let d4 = ac.dot(&bp);
    if d3 >= 0.0 && d4 <= d3 {
        return bp.norm_squared(); // vertex B
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let w = d1 / (d1 - d3);
        return (ap - ab * w).norm_squared(); // edge AB
    }
    let cp = p - c;
    let d5 = ab.dot(&cp);
    let d6 = ac.dot(&cp);
    if d6 >= 0.0 && d5 <= d6 {
        return cp.norm_squared(); // vertex C
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (ap - ac * w).norm_squared(); // edge AC
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (p - (b + (c - b) * w)).norm_squared(); // edge BC
    }
    // Interior: project onto the triangle plane via barycentric coords.
    let denom = 1.0 / (va + vb + vc);
    let bw = vb * denom;
    let cw = vc * denom;
    (p - (a + ab * bw + ac * cw)).norm_squared()
}

/// Unsigned distance from `point` to the nearest point on the mesh surface.
pub fn distance_to(mesh: &Mesh, point: &(f64, f64, f64)) -> Result<f64> {
    if mesh.triangles().is_empty() {
        return Err(BlockModelError::InvalidMesh("mesh has no triangles".into()));
    }
    let p = v(point);
    Ok((0..mesh.triangles().len())
        .map(|t| {
            let [a, b, c] = mesh.corners(t).map(Vector3::from);
            point_triangle_dist2(p, a, b, c)
        })
        .fold(f64::INFINITY, f64::min)
        .sqrt())
}

/// A mesh's triangles in a bounding-volume hierarchy, for distances from many
/// points. Gives the same distance as [`distance_to`].
#[derive(Clone)]
pub struct TriangleTree {
    triangles: Vec<[Vector3<f64>; 3]>,
    nodes: Vec<Node>,
    order: Vec<u32>,
    scale: f64,
}

#[derive(Clone)]
struct Node {
    bounds: Aabb,
    /// Leaf: `order[first..first + count]`. Inner: children `first` and
    /// `first + 1`, with `count` zero.
    first: u32,
    count: u32,
}

impl TriangleTree {
    pub fn new(mesh: &Mesh) -> Result<Self> {
        if mesh.triangles().is_empty() {
            return Err(BlockModelError::InvalidMesh("mesh has no triangles".into()));
        }
        let triangles: Vec<[Vector3<f64>; 3]> = (0..mesh.triangles().len())
            .map(|t| mesh.corners(t).map(Vector3::from))
            .collect();
        let bounds: Vec<Aabb> = triangles
            .iter()
            .map(|t| Aabb::of_points(t.iter().map(|v| [v.x, v.y, v.z])).expect("three corners"))
            .collect();
        let scale = bounds
            .iter()
            .flat_map(|b| b.min.into_iter().chain(b.max))
            .fold(1.0f64, |s, v| s.max(v.abs()));
        let mut tree = Self {
            triangles,
            nodes: vec![],
            order: (0..bounds.len() as u32).collect(),
            scale,
        };
        tree.nodes.push(tree.node(&bounds, 0, bounds.len()));
        let mut stack = vec![0];
        while let Some(n) = stack.pop() {
            let Node { first, count, .. } = tree.nodes[n];
            let (first, count) = (first as usize, count as usize);
            if count <= 4 {
                continue;
            }
            let b = tree.nodes[n].bounds;
            let axis = (0..3)
                .max_by(|&a, &c| (b.max[a] - b.min[a]).total_cmp(&(b.max[c] - b.min[c])))
                .expect("three axes");
            let center = |t: &u32| {
                let t = &bounds[*t as usize];
                t.min[axis] + t.max[axis]
            };
            let half = count / 2;
            tree.order[first..first + count].select_nth_unstable_by(half, |a, c| {
                center(a).total_cmp(&center(c)).then(a.cmp(c))
            });
            let children = tree.nodes.len();
            let left = tree.node(&bounds, first, half);
            let right = tree.node(&bounds, first + half, count - half);
            tree.nodes.extend([left, right]);
            tree.nodes[n].first = children as u32;
            tree.nodes[n].count = 0;
            stack.extend([children, children + 1]);
        }
        Ok(tree)
    }

    fn node(&self, bounds: &[Aabb], first: usize, count: usize) -> Node {
        let ids = &self.order[first..first + count];
        let corners = ids
            .iter()
            .flat_map(|&t| [bounds[t as usize].min, bounds[t as usize].max]);
        Node {
            bounds: Aabb::of_points(corners).expect("a node holds triangles"),
            first: first as u32,
            count: count as u32,
        }
    }

    /// Unsigned distance from `point` to the nearest point on the mesh.
    pub fn distance(&self, point: [f64; 3]) -> f64 {
        let p = Vector3::from(point);
        // Boxes farther than the best distance by more than rounding can
        // explain cannot hold a nearer triangle.
        let margin = 1e-8 * point.iter().fold(self.scale, |s, v| s.max(v.abs()));
        let reach = |n: &Node| {
            (0..3)
                .map(|a| {
                    (n.bounds.min[a] - p[a])
                        .max(p[a] - n.bounds.max[a])
                        .max(0.0)
                        .powi(2)
                })
                .sum::<f64>()
                .sqrt()
        };
        let mut best = f64::INFINITY;
        let mut stack = vec![0usize];
        while let Some(n) = stack.pop() {
            let node = &self.nodes[n];
            if reach(node) > best.sqrt() + margin {
                continue;
            }
            let (first, count) = (node.first as usize, node.count as usize);
            if count > 0 {
                for &t in &self.order[first..first + count] {
                    let [a, b, c] = self.triangles[t as usize];
                    best = best.min(point_triangle_dist2(p, a, b, c));
                }
            } else {
                let (near, far) = if reach(&self.nodes[first]) <= reach(&self.nodes[first + 1]) {
                    (first, first + 1)
                } else {
                    (first + 1, first)
                };
                stack.extend([far, near]);
            }
        }
        best.sqrt()
    }
}

/// Signed distance to a closed mesh: negative inside, positive outside.
pub fn signed_distance_to(mesh: &Mesh, point: &(f64, f64, f64)) -> Result<f64> {
    let d = distance_to(mesh, point)?;
    Ok(if crate::is_inside(mesh, point)? {
        -d
    } else {
        d
    })
}

/// Signed vertical distance from each point to a surface such as topography:
/// the point's z minus the surface elevation at its (x, y), positive above.
/// NaN where a coordinate is NaN or no triangle covers the point in plan. Where the surface overlaps
/// itself in plan, the highest elevation counts.
pub fn vertical_distance(mesh: &Mesh, points: &[(f64, f64, f64)]) -> Result<Vec<f64>> {
    let surface = Surface::new(mesh)?;
    Ok(points
        .par_iter()
        .map(|&(x, y, z)| surface.elevation(x, y).map_or(f64::NAN, |e| z - e))
        .collect())
}

/// A surface such as topography, its triangles binned in plan for elevation
/// lookups.
#[derive(Clone)]
pub struct Surface {
    triangles: Vec<[[f64; 3]; 3]>,
    grid: Vec<Vec<u32>>,
    side: usize,
    lo: [f64; 3],
    hi: [f64; 3],
    step: [f64; 2],
}

impl Surface {
    pub fn new(mesh: &Mesh) -> Result<Self> {
        let (lo, hi) = mesh
            .bounds()
            .filter(|_| !mesh.triangles().is_empty())
            .ok_or_else(|| BlockModelError::InvalidMesh("mesh has no triangles".into()))?;
        let triangles: Vec<[[f64; 3]; 3]> = (0..mesh.triangles().len())
            .map(|t| mesh.corners(t))
            .filter(|[a, b, c]| (b[0] - a[0]) * (c[1] - a[1]) != (c[0] - a[0]) * (b[1] - a[1]))
            .collect();
        let side = ((triangles.len() as f64).sqrt().ceil() as usize).clamp(1, 2048);
        let step = [(hi[0] - lo[0]) / side as f64, (hi[1] - lo[1]) / side as f64];
        let mut surface = Self {
            triangles,
            grid: vec![vec![]; side * side],
            side,
            lo,
            hi,
            step,
        };
        for t in 0..surface.triangles.len() {
            let corners = surface.triangles[t];
            let span = |axis: usize| {
                let values = corners.map(|p| p[axis]);
                surface.cell(values.into_iter().fold(f64::INFINITY, f64::min), axis)
                    ..=surface.cell(values.into_iter().fold(f64::NEG_INFINITY, f64::max), axis)
            };
            let (rows, columns) = (span(1), span(0));
            for j in rows {
                for i in columns.clone() {
                    surface.grid[j * side + i].push(t as u32);
                }
            }
        }
        Ok(surface)
    }

    fn cell(&self, v: f64, axis: usize) -> usize {
        if self.step[axis] > 0.0 {
            (((v - self.lo[axis]) / self.step[axis]) as usize).min(self.side - 1)
        } else {
            0
        }
    }

    /// Lowest and highest corners of the surface.
    pub fn bounds(&self) -> ([f64; 3], [f64; 3]) {
        (self.lo, self.hi)
    }

    /// Plan bins along x and y.
    pub fn resolution(&self) -> [usize; 2] {
        [self.side; 2]
    }

    /// Surface elevation at `(x, y)`, the highest where it overlaps itself;
    /// `None` where no triangle covers the point.
    pub fn elevation(&self, x: f64, y: f64) -> Option<f64> {
        let (lo, hi) = (self.lo, self.hi);
        if !(x >= lo[0] && x <= hi[0] && y >= lo[1] && y <= hi[1]) {
            return None;
        }
        self.grid[self.cell(y, 1) * self.side + self.cell(x, 0)]
            .iter()
            .filter_map(|&t| {
                let [a, b, c] = self.triangles[t as usize];
                let d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]);
                let u = ((b[1] - c[1]) * (x - c[0]) + (c[0] - b[0]) * (y - c[1])) / d;
                let v = ((c[1] - a[1]) * (x - c[0]) + (a[0] - c[0]) * (y - c[1])) / d;
                let w = 1.0 - u - v;
                (u.min(v).min(w) >= -1e-12).then(|| u * a[2] + v * b[2] + w * c[2])
            })
            .reduce(f64::max)
    }
}

/// Distance from a 2-D point to a segment `[a, b]`.
fn point_segment_dist_2d(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    let (abx, aby) = (b.0 - a.0, b.1 - a.1);
    let (apx, apy) = (p.0 - a.0, p.1 - a.1);
    let len2 = abx * abx + aby * aby;
    let t = if len2 <= 0.0 {
        0.0
    } else {
        ((apx * abx + apy * aby) / len2).clamp(0.0, 1.0)
    };
    let (cx, cy) = (a.0 + t * abx, a.1 + t * aby);
    ((p.0 - cx).powi(2) + (p.1 - cy).powi(2)).sqrt()
}

/// Even-odd point-in-polygon test for a closed ring `polygon` (last vertex need
/// not repeat the first).
pub fn point_in_polygon(point: (f64, f64), polygon: &[(f64, f64)]) -> bool {
    let n = polygon.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = polygon[i];
        let (xj, yj) = polygon[j];
        if ((yi > point.1) != (yj > point.1))
            && (point.0 < (xj - xi) * (point.1 - yi) / (yj - yi) + xi)
        {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Unsigned distance from a 2-D `point` to the boundary of a closed `polygon`.
pub fn polygon_distance(point: (f64, f64), polygon: &[(f64, f64)]) -> Result<f64> {
    let n = polygon.len();
    if n < 2 {
        return Err(BlockModelError::InvalidMesh(
            "polygon needs ≥ 2 vertices".into(),
        ));
    }
    let mut best = f64::INFINITY;
    for i in 0..n {
        let a = polygon[i];
        let b = polygon[(i + 1) % n];
        best = best.min(point_segment_dist_2d(point, a, b));
    }
    Ok(best)
}

/// Signed distance to a closed `polygon`: negative inside, positive outside.
pub fn polygon_signed_distance(point: (f64, f64), polygon: &[(f64, f64)]) -> Result<f64> {
    let d = polygon_distance(point, polygon)?;
    if point_in_polygon(point, polygon) {
        Ok(-d)
    } else {
        Ok(d)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A unit tetrahedron mesh (closed solid).
    fn tetra() -> Mesh {
        Mesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
        )
        .unwrap()
    }

    /// The tree gives exactly the distance of the full scan: on, near and far
    /// from the surface, on open and closed meshes, far from the origin.
    #[test]
    fn tree_distance_matches_the_full_scan() {
        let shift = |m: Mesh, by: [f64; 3]| {
            let vertices = m
                .vertices()
                .iter()
                .map(|v| [0, 1, 2].map(|a| v[a] + by[a]))
                .collect();
            Mesh::new(vertices, m.triangles().to_vec()).unwrap()
        };
        let utm = [500_000.0, 7_000_000.0, 1_000.0];
        let open = Mesh::new(
            vec![
                [0.0, 0.0, 0.0],
                [4.0, 0.0, 1.0],
                [0.0, 4.0, 2.0],
                [4.0, 4.0, 0.0],
            ],
            vec![[0, 1, 2], [1, 3, 2]],
        )
        .unwrap();
        let meshes = [
            tetra(),
            open,
            crate::solid::tests::cube(0.0, 3.0),
            crate::subblock::tests::sphere(3.0),
            shift(crate::subblock::tests::sphere(3.0), utm),
        ];
        for mesh in &meshes {
            let tree = TriangleTree::new(mesh).unwrap();
            let o = mesh.bounds().unwrap().0;
            for i in -8..=20 {
                for j in -8..=20 {
                    for k in -8..=20 {
                        let p = [i, j, k].map(|v| v as f64 * 0.5);
                        let p = [0, 1, 2].map(|a| o[a].floor() + p[a]);
                        let exact = distance_to(mesh, &(p[0], p[1], p[2])).unwrap();
                        assert_eq!(tree.distance(p).to_bits(), exact.to_bits(), "{p:?}");
                    }
                }
            }
        }
        let empty = Mesh::new(vec![[0.0; 3]], vec![]).unwrap();
        assert!(TriangleTree::new(&empty).is_err());
    }

    #[test]
    fn distance_to_a_face_a_vertex_and_the_interior() {
        let m = tetra();
        // Point straight below the base (z = -2) → distance 2 to the z=0 face.
        let face = distance_to(&m, &(0.2, 0.2, -2.0)).unwrap();
        assert!((face - 2.0).abs() < 1e-9, "distance {face}");
        // Far along +x from vertex (1,0,0).
        let vertex = distance_to(&m, &(4.0, 0.0, 0.0)).unwrap();
        assert!((vertex - 3.0).abs() < 1e-9, "distance {vertex}");
        let inside = signed_distance_to(&m, &(0.1, 0.1, 0.1)).unwrap();
        assert!(
            inside < 0.0,
            "signed distance {inside} should be negative inside"
        );
        let outside = signed_distance_to(&m, &(2.0, 2.0, 2.0)).unwrap();
        assert!(outside > 0.0);
    }

    /// Theory check: on a triangulated plane z = a x + b y + c the vertical
    /// distance is z_p - (a x_p + b y_p + c); off the footprint it is NaN.
    #[test]
    fn vertical_distance_to_a_tilted_plane() {
        let (a, b, c) = (0.3, -0.2, 100.0);
        let n = 20;
        let mut vertices = vec![];
        for j in 0..=n {
            for i in 0..=n {
                let (x, y) = (i as f64 * 5.0, j as f64 * 5.0);
                vertices.push([x, y, a * x + b * y + c]);
            }
        }
        let at = |i: u32, j: u32| j * (n + 1) + i;
        let mut triangles = vec![];
        for j in 0..n {
            for i in 0..n {
                triangles.push([at(i, j), at(i + 1, j), at(i + 1, j + 1)]);
                triangles.push([at(i, j), at(i + 1, j + 1), at(i, j + 1)]);
            }
        }
        let mesh = Mesh::new(vertices, triangles).unwrap();
        let points: Vec<_> = (0..500)
            .map(|k| {
                let k = k as f64;
                (
                    (k * 7.31) % 100.0,
                    (k * 3.17) % 100.0,
                    80.0 + (k * 1.93) % 60.0,
                )
            })
            .collect();
        let d = vertical_distance(&mesh, &points).unwrap();
        for (&(x, y, z), d) in points.iter().zip(&d) {
            assert!(
                (d - (z - (a * x + b * y + c))).abs() < 1e-9,
                "{d} at {x}, {y}, {z}"
            );
        }
        let outside = vertical_distance(&mesh, &[(-1.0, 50.0, 0.0), (50.0, 100.5, 0.0)]).unwrap();
        assert!(outside.iter().all(|d| d.is_nan()));
        let nan = f64::NAN;
        let missing = [(nan, 50.0, 0.0), (50.0, nan, 0.0), (50.0, 50.0, nan)];
        let missing = vertical_distance(&mesh, &missing).unwrap();
        assert!(missing.iter().all(|d| d.is_nan()));
    }

    #[test]
    fn polygon_distance_and_containment() {
        let square = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)];
        // Outside, 3 to the left of the edge x=0.
        assert!((polygon_distance((-3.0, 5.0), &square).unwrap() - 3.0).abs() < 1e-9);
        assert!(point_in_polygon((5.0, 5.0), &square));
        assert!(!point_in_polygon((15.0, 5.0), &square));
        // Inside: signed distance negative, magnitude = distance to nearest edge (2).
        let sd = polygon_signed_distance((2.0, 5.0), &square).unwrap();
        assert!((sd + 2.0).abs() < 1e-9, "signed {sd}");
    }
}
