//! Search neighborhoods for local estimation.
//!
//! Selects the samples used to estimate a target location, honoring an
//! anisotropic search ellipsoid, min/max sample counts, a per-hole cap, and
//! optional balancing over octants or angular sectors. A target whose
//! selection breaks a sector or hole rule fails as one with too few samples
//! does, and goes to the next pass. [`SearchTree`] answers the same query as
//! [`neighbors`] from a grid of cells visited nearest first.

use std::cell::Cell;
use std::cmp::Reverse;
use std::collections::hash_map::Entry;
use std::collections::{BinaryHeap, HashMap};

use boitata_core::block_frame;
use nalgebra::{Matrix3, Vector3};
use serde::{Deserialize, Serialize};
use variogram::{Angles, Anisotropy, Variogram};

use crate::Sample;
use crate::error::{EstimError, Result};

mod grid;
use grid::{Grid, d2};

type LocalHeap = BinaryHeap<Reverse<(u64, u32)>>;

thread_local! {
    static LOCAL_HEAP: Cell<LocalHeap> = const { Cell::new(LocalHeap::new()) };
}

type Point = (f64, f64, f64);

/// Most plane sectors a search may balance over.
pub const MAX_SECTORS: usize = 360;

/// Search-neighborhood parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Search {
    pub min_samples: usize,
    pub max_samples: usize,
    /// Search radius in the metric of the ellipsoid: meters along the major
    /// axis when the anisotropy ranges are ratios (major = 1).
    #[serde(with = "boitata_core::nonfinite")]
    pub radius: f64,
    /// Maximum samples taken from any single drill hole (requires `Sample::hole`).
    pub max_per_hole: Option<usize>,
    /// Balance samples across the octants of the search ellipsoid around the
    /// target, or its quadrants when the data are 2D (one elevation).
    pub octant: bool,
    /// Balance samples across equal angular sectors in the plane of the
    /// search ellipsoid's major and semi-major axes, the first starting at
    /// the major axis; exclusive with `octant`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sectors: Option<PlaneSectors>,
    /// Search ellipsoid; without it the variogram's anisotropy is used.
    #[serde(default)]
    pub anisotropy: Option<Anisotropy>,
    /// Samples above a threshold only inform targets within a smaller radius.
    #[serde(default)]
    pub high_grade: Option<HighGrade>,
    /// Samples of another domain than the target's only inform it within a
    /// distance; without it domain boundaries are hard.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub soft: Option<Soft>,
    /// Per-target sample count: the fewest samples from `min_samples` whose
    /// kriging meets the calibration, `max_samples` when none does.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration: Option<Calibration>,
    /// With `octant`, the most samples from each octant (quadrant with 2D
    /// data); without it `max_samples` over their count, rounded up.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_per_octant: Option<usize>,
    /// Fewest octants or sectors holding a selected sample; a target with
    /// fewer fails.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_sectors: Option<usize>,
    /// Most consecutive empty octants or sectors; a target with a longer run
    /// fails. Plane sectors follow each other around the circle; octants
    /// around the ellipsoid's minor axis, the four above the major /
    /// semi-major plane apart from the four below, and with 2D data the four
    /// quadrants.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_empty_sectors: Option<usize>,
    /// Fewest distinct drill holes among the selected samples, a sample
    /// without a hole counting as one of its own; a target with fewer fails.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_holes: Option<usize>,
}

/// Angular sectors in the plane of the search ellipsoid's major and
/// semi-major axes, each holding at most `max_per_sector` samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlaneSectors {
    pub count: usize,
    pub max_per_sector: usize,
}

/// A kriging quality a search is calibrated to reach per target.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Calibration {
    /// Slope of regression of true on estimated values at least this.
    Slope(#[serde(with = "boitata_core::nonfinite")] f64),
    /// Kriging efficiency at least this.
    Efficiency(#[serde(with = "boitata_core::nonfinite")] f64),
}

/// Soft domain boundaries: a sample of another domain informs a target only
/// when strictly closer than the distance of their pair, measured in the
/// same ellipsoid as [`Search::radius`], so 0 is a hard boundary and
/// infinity pools the domains. Pairs not listed are hard.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Soft<L = u32> {
    /// One distance for every pair of domains, both ways.
    All(#[serde(with = "boitata_core::nonfinite")] f64),
    /// Distances from a target's domain to a sample's domain, one way.
    Pairs(Vec<SoftPair<L>>),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SoftPair<L = u32> {
    pub target: L,
    pub sample: L,
    #[serde(with = "boitata_core::nonfinite")]
    pub distance: f64,
}

impl<L: PartialEq> Soft<L> {
    /// Distance within which samples of domain `sample` inform targets of
    /// domain `target`; 0 when the pair is hard.
    pub fn distance(&self, target: &L, sample: &L) -> f64 {
        match self {
            Soft::All(d) => *d,
            Soft::Pairs(pairs) => pairs
                .iter()
                .find(|p| p.target == *target && p.sample == *sample)
                .map_or(0.0, |p| p.distance),
        }
    }
}

/// Samples valued above `threshold` are restricted beyond `radius`, measured
/// in the same ellipsoid as [`Search::radius`], or in `anisotropy` when
/// given (ratios, major = 1, so `radius` is along its major axis).
/// `threshold` is in data units, also in simulators that krige normal
/// scores.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HighGrade {
    #[serde(with = "boitata_core::nonfinite")]
    pub threshold: f64,
    #[serde(with = "boitata_core::nonfinite")]
    pub radius: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anisotropy: Option<Anisotropy>,
    #[serde(default)]
    pub mode: HighGradeMode,
}

/// What happens to a high-grade sample beyond the restricted distance.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HighGradeMode {
    /// Left out of the search.
    #[default]
    Drop,
    /// Kept, with its value capped at the threshold.
    Clamp,
}

impl HighGrade {
    pub fn new(threshold: f64, radius: f64) -> Self {
        Self {
            threshold,
            radius,
            anisotropy: None,
            mode: HighGradeMode::Drop,
        }
    }

    /// Whether a sample of `value` at `loc`, at `distance` from `target` in
    /// the search ellipsoid, lies beyond the restriction.
    fn beyond(&self, target: &Point, loc: &Point, value: f64, distance: f64) -> bool {
        value > self.threshold
            && match &self.anisotropy {
                Some(a) => a.lag(target, loc),
                None => distance,
            } > self.radius
    }
}

impl Default for Search {
    fn default() -> Self {
        Self {
            min_samples: 4,
            max_samples: 16,
            radius: f64::INFINITY,
            max_per_hole: None,
            octant: false,
            sectors: None,
            anisotropy: None,
            high_grade: None,
            soft: None,
            calibration: None,
            max_per_octant: None,
            min_sectors: None,
            max_empty_sectors: None,
            min_holes: None,
        }
    }
}

impl Search {
    /// Whether the search balances samples over octants or sectors.
    pub fn balances(&self) -> bool {
        self.octant || self.sectors.is_some()
    }

    /// An error unless the sample counts and the sector and hole rules are
    /// consistent.
    pub fn check(&self) -> Result<()> {
        let invalid = |m: &str| Err(EstimError::InvalidParameters(m.into()));
        if self.radius.is_nan()
            || self.radius <= 0.0
            || self.max_samples == 0
            || self.min_samples > self.max_samples
        {
            return invalid("need radius > 0 and 1 <= min_samples <= max_samples");
        }
        let (count, ring) = match self.sectors {
            Some(_) if self.octant => return invalid("give octant or sectors, not both"),
            Some(PlaneSectors {
                count,
                max_per_sector,
            }) if !(2..=MAX_SECTORS).contains(&count) || max_per_sector == 0 => {
                return invalid("sectors need 2 <= count <= 360 and max_per_sector >= 1");
            }
            Some(p) => (p.count, p.count),
            None if self.octant => (8, 4),
            None => (0, 0),
        };
        match self.max_per_octant {
            Some(_) if !self.octant => return invalid("max_per_octant needs octant"),
            Some(0) => return invalid("max_per_sector must be >= 1"),
            _ => {}
        }
        let rules = self.min_sectors.is_some() || self.max_empty_sectors.is_some();
        if rules && !self.balances() {
            return invalid("min_sectors and max_empty_sectors need octant or sectors");
        }
        if let Some(n) = self.min_sectors
            && (n == 0 || n > count || n > self.max_samples)
        {
            return invalid(
                "min_sectors must be at least 1 and at most the number of sectors (8 octants) \
                 and max_samples",
            );
        }
        if self.max_empty_sectors.is_some_and(|n| n >= ring) {
            return invalid(
                "max_empty_sectors must be below the number of sectors (4 octants per half)",
            );
        }
        if self
            .min_holes
            .is_some_and(|n| n == 0 || n > self.max_samples)
        {
            return invalid("min_holes must be at least 1 and at most max_samples");
        }
        Ok(())
    }

    /// Whether a sample of `value` and `domain` at `loc`, `distance` from a
    /// target of domain `target_domain`, may inform it under the high-grade
    /// and soft-boundary rules.
    fn admits(
        &self,
        target: &Point,
        target_domain: Option<u32>,
        loc: &Point,
        value: f64,
        domain: Option<u32>,
        distance: f64,
    ) -> bool {
        let high = self.high_grade.as_ref().is_some_and(|h| {
            h.mode == HighGradeMode::Drop && h.beyond(target, loc, value, distance)
        });
        let reached = match (target_domain, domain) {
            (Some(t), Some(s)) if t != s => {
                distance < self.soft.as_ref().map_or(0.0, |r| r.distance(&t, &s))
            }
            _ => true,
        };
        !high && reached
    }

    /// The threshold when a sample of `value` at `loc`, `distance` from
    /// `target`, is capped by a clamping high-grade restriction.
    pub fn cap(&self, target: &Point, loc: &Point, value: f64, distance: f64) -> Option<f64> {
        self.high_grade
            .as_ref()
            .filter(|h| h.mode == HighGradeMode::Clamp && h.beyond(target, loc, value, distance))
            .map(|h| h.threshold)
    }

    /// Whether high-grade samples may be capped rather than left out.
    pub fn clamps(&self) -> bool {
        self.high_grade
            .as_ref()
            .is_some_and(|h| h.mode == HighGradeMode::Clamp)
    }
}

/// An error when a search clamps high grades for an estimator that
/// cannot, named `what`.
pub fn unclamped(searches: &[Search], what: &str) -> Result<()> {
    match searches.iter().any(Search::clamps) {
        true => Err(EstimError::InvalidParameters(format!(
            "{what} does not clamp high grades; use mode drop"
        ))),
        false => Ok(()),
    }
}

/// The samples at `chosen` for `target`, as selected by [`neighbors`] with
/// the same arguments, their values capped by a clamping restriction.
pub fn take(
    target: &Point,
    chosen: &[usize],
    samples: &[Sample],
    params: &Search,
    vg: Option<&Variogram>,
) -> Vec<Sample> {
    let space = Space::new(metric(params, vg), samples.iter().map(|s| &s.loc));
    chosen
        .iter()
        .map(|&i| {
            let mut s = samples[i].clone();
            if params.clamps() {
                let d = space.distance(target, &s.loc);
                if let Some(t) = params.cap(target, &s.loc, s.value, d) {
                    s.value = t;
                }
            }
            s
        })
        .collect()
}

fn metric<'a>(params: &'a Search, vg: Option<&'a Variogram>) -> Option<&'a Anisotropy> {
    params
        .anisotropy
        .as_ref()
        .or_else(|| vg.and_then(|v| v.anisotropy.as_ref()))
}

/// Whether `a` with variogram `va` and `b` with `vb` select the same
/// neighbors from the same sample locations, whatever the values: same
/// parameters and ellipsoid, and no high-grade restriction, which depends
/// on values.
pub fn same_neighborhood(
    a: &Search,
    va: Option<&Variogram>,
    b: &Search,
    vb: Option<&Variogram>,
) -> bool {
    a.high_grade.is_none()
        && b.high_grade.is_none()
        && a.min_samples == b.min_samples
        && a.max_samples == b.max_samples
        && a.radius == b.radius
        && a.max_per_hole == b.max_per_hole
        && a.octant == b.octant
        && a.sectors == b.sectors
        && a.max_per_octant == b.max_per_octant
        && a.min_sectors == b.min_sectors
        && a.max_empty_sectors == b.max_empty_sectors
        && a.min_holes == b.min_holes
        && a.soft == b.soft
        && metric(a, va).map(|m| &m.angles) == metric(b, vb).map(|m| &m.angles)
}

/// Indices of `searches` grouped by [`same_neighborhood`]: each group in
/// index order, groups in the order of their first index.
pub fn neighborhood_groups(searches: &[(&Search, Option<&Variogram>)]) -> Vec<Vec<usize>> {
    let mut groups: Vec<Vec<usize>> = vec![];
    for (i, &(s, v)) in searches.iter().enumerate() {
        match groups.iter_mut().find(|g| {
            let (t, w) = searches[g[0]];
            same_neighborhood(s, v, t, w)
        }) {
            Some(g) => g.push(i),
            None => groups.push(vec![i]),
        }
    }
    groups
}

/// Sectors around a target: octants split by the axes of the search
/// ellipsoid, or quadrants split by its horizontal axes when the data are 2D,
/// or `plane` equal angular sectors in its major / semi-major plane.
#[derive(Clone, Copy)]
struct Sectors {
    axes: Matrix3<f64>,
    is_identity: bool,
    planar: bool,
    plane: Option<usize>,
}

impl Sectors {
    /// Axes of `aniso` as (x, y, z) at zero rotation, so an unrotated
    /// ellipsoid splits along the coordinate axes.
    fn new(aniso: Option<&Anisotropy>, planar: bool, params: &Search) -> Self {
        let is_identity = aniso.is_none();
        let axes = aniso.map_or_else(Matrix3::identity, |a| {
            let Angles {
                azimuth, dip, rake, ..
            } = a.angles;
            block_frame([azimuth, dip, rake])
        });
        Self {
            axes,
            is_identity,
            planar,
            plane: params.sectors.map(|p| p.count),
        }
    }

    fn count(&self) -> usize {
        match self.plane {
            Some(n) => n,
            None if self.planar => 4,
            None => 8,
        }
    }

    /// Sector (0..count) of `s` around `target`.
    #[inline]
    fn of(&self, target: &Point, s: &Point) -> usize {
        let (dx, dy, dz) = if self.is_identity {
            (s.0 - target.0, s.1 - target.1, s.2 - target.2)
        } else {
            let d = self.axes * Vector3::new(s.0 - target.0, s.1 - target.1, s.2 - target.2);
            (d.x, d.y, d.z)
        };
        if let Some(n) = self.plane {
            // block_frame puts the major axis on y and the semi-major on -x
            let turn = (-dx).atan2(dy).rem_euclid(std::f64::consts::TAU);
            return ((turn / std::f64::consts::TAU * n as f64) as usize).min(n - 1);
        }
        let bx = (dx >= 0.0) as usize;
        let by = (dy >= 0.0) as usize;
        if self.planar {
            (bx << 1) | by
        } else {
            let bz = (dz >= 0.0) as usize;
            (bx << 2) | (by << 1) | bz
        }
    }

    /// Longest run of consecutive sectors that `counts` leaves empty, as
    /// [`Search::max_empty_sectors`] follows them.
    fn longest_empty(&self, counts: &[usize]) -> usize {
        let rings: Vec<Vec<usize>> = match self.plane {
            Some(n) => vec![(0..n).collect()],
            None if self.planar => vec![vec![3, 1, 0, 2]],
            None => vec![vec![7, 3, 1, 5], vec![6, 2, 0, 4]],
        };
        rings
            .iter()
            .map(|ring| {
                if ring.iter().all(|&s| counts[s] == 0) {
                    return ring.len();
                }
                let (mut run, mut longest) = (0, 0);
                for &s in ring.iter().chain(ring) {
                    run = if counts[s] == 0 { run + 1 } else { 0 };
                    longest = longest.max(run);
                }
                longest
            })
            .max()
            .unwrap_or(0)
    }
}

/// Whether every point shares one elevation.
fn planar<'a>(mut locs: impl Iterator<Item = &'a Point>) -> bool {
    let z = locs.next().map(|p| p.2);
    locs.all(|p| Some(p.2) == z)
}

const INLINE_HOLES: usize = 32;

/// Greedy selection over candidates offered by increasing distance.
struct Selector<'a> {
    target: &'a Point,
    params: &'a Search,
    sectors: &'a Sectors,
    chosen: Vec<usize>,
    track_holes: bool,
    hole_inline: [(u32, usize); INLINE_HOLES],
    hole_len: usize,
    hole_extra: Vec<(u32, usize)>,
    untagged: usize,
    balances: bool,
    sector_inline: [usize; 8],
    sector_extra: Vec<usize>,
    sector_count: usize,
    sector_cap: usize,
}

impl<'a> Selector<'a> {
    fn new(target: &'a Point, params: &'a Search, sectors: &'a Sectors) -> Self {
        let balances = params.balances();
        let sector_count = if balances { sectors.count() } else { 0 };
        let sector_extra = if sector_count > 8 {
            vec![0; sector_count]
        } else {
            Vec::new()
        };
        let track_holes = params.max_per_hole.is_some() || params.min_holes.is_some();
        Self {
            target,
            params,
            sectors,
            chosen: Vec::with_capacity(params.max_samples.min(64)),
            track_holes,
            hole_inline: [(0, 0); INLINE_HOLES],
            hole_len: 0,
            hole_extra: Vec::new(),
            untagged: 0,
            balances,
            sector_inline: [0; 8],
            sector_extra,
            sector_count,
            sector_cap: match (params.sectors, params.octant) {
                (Some(p), _) => p.max_per_sector,
                (None, true) => params
                    .max_per_octant
                    .unwrap_or(params.max_samples.div_ceil(sectors.count())),
                (None, false) => usize::MAX,
            },
        }
    }

    #[inline]
    fn full(&self) -> bool {
        self.chosen.len() >= self.params.max_samples
    }

    #[inline]
    fn find_hole(&self, h: u32) -> Option<usize> {
        for k in 0..self.hole_len {
            if self.hole_inline[k].0 == h {
                return Some(k);
            }
        }
        self.hole_extra
            .iter()
            .position(|p| p.0 == h)
            .map(|k| INLINE_HOLES + k)
    }

    #[inline]
    fn hole_count(&self, idx: usize) -> usize {
        if idx < INLINE_HOLES {
            self.hole_inline[idx].1
        } else {
            self.hole_extra[idx - INLINE_HOLES].1
        }
    }

    #[inline]
    fn inc_hole(&mut self, idx: usize) {
        if idx < INLINE_HOLES {
            self.hole_inline[idx].1 += 1;
        } else {
            self.hole_extra[idx - INLINE_HOLES].1 += 1;
        }
    }

    #[inline]
    fn push_hole(&mut self, h: u32) {
        if self.hole_len < INLINE_HOLES {
            self.hole_inline[self.hole_len] = (h, 1);
            self.hole_len += 1;
        } else {
            self.hole_extra.push((h, 1));
        }
    }

    #[inline]
    fn sector_slice(&self) -> &[usize] {
        if self.sector_count > 8 {
            &self.sector_extra
        } else {
            &self.sector_inline[..self.sector_count]
        }
    }

    /// Offers sample `idx`; true once the selection is full.
    #[inline]
    fn offer(&mut self, idx: usize, loc: &Point, hole: Option<u32>) -> bool {
        if self.full() {
            return true;
        }
        let seen = if self.track_holes {
            hole.and_then(|h| self.find_hole(h))
        } else {
            None
        };
        if let (Some(cap), Some(k)) = (self.params.max_per_hole, seen)
            && self.hole_count(k) >= cap
        {
            return false;
        }
        if self.balances {
            let o = self.sectors.of(self.target, loc);
            let count = if self.sector_count > 8 {
                &mut self.sector_extra[o]
            } else {
                &mut self.sector_inline[o]
            };
            if *count >= self.sector_cap {
                return false;
            }
            *count += 1;
        }
        if self.track_holes {
            match (hole, seen) {
                (Some(_), Some(k)) => self.inc_hole(k),
                (Some(h), None) => self.push_hole(h),
                (None, _) => self.untagged += 1,
            }
        }
        self.chosen.push(idx);
        self.full()
    }

    /// The selection, or why it breaks the sample-count, sector or hole
    /// rules.
    fn finish(self) -> Result<Vec<usize>> {
        let p = self.params;
        let fail = |m: String| Err(EstimError::SearchFailed(m));
        if self.chosen.len() < p.min_samples {
            return fail(format!(
                "found {} samples, need at least {}",
                self.chosen.len(),
                p.min_samples
            ));
        }
        if let Some(n) = p.min_sectors {
            let held = self.sector_slice().iter().filter(|&&c| c > 0).count();
            if held < n {
                return fail(format!("samples in {held} sectors, need at least {n}"));
            }
        }
        if let Some(n) = p.max_empty_sectors {
            let run = self.sectors.longest_empty(self.sector_slice());
            if run > n {
                return fail(format!("{run} consecutive empty sectors, at most {n}"));
            }
        }
        if let Some(n) = p.min_holes {
            let holes = self.hole_len + self.hole_extra.len() + self.untagged;
            if holes < n {
                return fail(format!("samples from {holes} holes, need at least {n}"));
            }
        }
        Ok(self.chosen)
    }
}

/// Greedy selection over candidates ordered by increasing distance.
fn select(
    target: &Point,
    ordered: impl IntoIterator<Item = usize>,
    loc: impl Fn(usize) -> Point,
    hole: impl Fn(usize) -> Option<u32>,
    params: &Search,
    sectors: &Sectors,
) -> Result<Vec<usize>> {
    let mut selector = Selector::new(target, params, sectors);
    for idx in ordered {
        if selector.offer(idx, &loc(idx), hole(idx)) {
            break;
        }
    }
    selector.finish()
}

/// Ordered candidates with samples of different domains at one location
/// reduced to one, which takes the place of the first: the one of the
/// target's `domain` if any, otherwise the first. Nothing changes without a
/// target domain.
fn one_per_location(
    ordered: impl IntoIterator<Item = usize>,
    loc: impl Fn(usize) -> Point,
    of: impl Fn(usize) -> Option<u32>,
    domain: Option<u32>,
) -> Vec<usize> {
    let ordered = ordered.into_iter();
    if domain.is_none() {
        return ordered.collect();
    }
    let key = |i: usize| {
        let (x, y, z) = loc(i);
        [x + 0.0, y + 0.0, z + 0.0].map(f64::to_bits)
    };
    let mut at: HashMap<[u64; 3], usize> = HashMap::new();
    let mut out = Vec::new();
    for i in ordered {
        match at.entry(key(i)) {
            Entry::Vacant(e) => {
                e.insert(out.len());
                out.push(i);
            }
            Entry::Occupied(e) => {
                let first = &mut out[*e.get()];
                if of(*first) != domain && of(i) == domain {
                    *first = i;
                }
            }
        }
    }
    out
}

/// Select neighbor sample indices for a target location by scanning every
/// sample; the reference for [`SearchTree`].
pub fn neighbors(
    target: &Point,
    samples: &[Sample],
    params: &Search,
    vg: Option<&Variogram>,
) -> Result<Vec<usize>> {
    neighbors_in(target, None, samples, params, vg)
}

/// As [`neighbors`] for a target of `domain`: samples of other domains are
/// kept only within [`Search::soft`].
pub fn neighbors_in(
    target: &Point,
    domain: Option<u32>,
    samples: &[Sample],
    params: &Search,
    vg: Option<&Variogram>,
) -> Result<Vec<usize>> {
    let aniso = metric(params, vg);
    let space = Space::new(aniso, samples.iter().map(|s| &s.loc));
    let query = space.project(target);
    let radius2 = params.radius * params.radius;
    let mut cand: Vec<(usize, f64)> = samples
        .iter()
        .enumerate()
        .map(|(i, s)| (i, d2(&space.project(&s.loc), &query)))
        .filter(|&(i, d2)| {
            let s = &samples[i];
            d2 <= radius2 && params.admits(target, domain, &s.loc, s.value, s.domain, d2.sqrt())
        })
        .collect();
    cand.sort_by(|a, b| a.1.total_cmp(&b.1));
    let ordered = one_per_location(
        cand.into_iter().map(|c| c.0),
        |i| samples[i].loc,
        |i| samples[i].domain,
        domain,
    );
    let sectors = Sectors::new(
        aniso,
        params.octant && planar(samples.iter().map(|s| &s.loc)),
        params,
    );
    select(
        target,
        ordered,
        |i| samples[i].loc,
        |i| samples[i].hole,
        params,
        &sectors,
    )
}

/// Samples indexed for repeated neighborhood queries. Points are stored in
/// the search ellipsoid's frame, where the ellipsoid is a sphere, in a grid
/// of cells visited nearest first. Samples can be added after construction.
pub struct SearchTree {
    index: Grid,
    space: Space,
    points: Vec<[f64; 3]>,
    locs: Vec<Point>,
    holes: Vec<Option<u32>>,
    values: Vec<f64>,
    domains: Vec<Option<u32>>,
    params: Search,
    sectors: Sectors,
}

/// The search ellipsoid's frame, applied to offsets from `origin`, the first
/// finite sample location, so large coordinates cancel exactly before the
/// rotation. The scan and the tree measure every distance here.
#[derive(Clone, Copy)]
struct Space {
    frame: Matrix3<f64>,
    is_identity: bool,
    origin: Option<Point>,
}

impl Space {
    fn new<'a>(aniso: Option<&Anisotropy>, locs: impl IntoIterator<Item = &'a Point>) -> Self {
        let mut space = Self {
            frame: aniso.map_or_else(Matrix3::identity, Anisotropy::matrix),
            is_identity: aniso.is_none(),
            origin: None,
        };
        for p in locs {
            if space.anchor(p) {
                break;
            }
        }
        space
    }

    /// Takes `p` as the origin if there is none and it is finite; true once
    /// there is an origin.
    fn anchor(&mut self, p: &Point) -> bool {
        if self.origin.is_none() && [p.0, p.1, p.2].iter().all(|v| v.is_finite()) {
            self.origin = Some(*p);
        }
        self.origin.is_some()
    }

    #[inline]
    fn project(&self, p: &Point) -> [f64; 3] {
        let o = self.origin.unwrap_or_default();
        if self.is_identity {
            return [p.0 - o.0, p.1 - o.1, p.2 - o.2];
        }
        let q = self.frame * Vector3::new(p.0 - o.0, p.1 - o.1, p.2 - o.2);
        [q.x, q.y, q.z]
    }

    fn distance(&self, a: &Point, b: &Point) -> f64 {
        d2(&self.project(a), &self.project(b)).sqrt()
    }
}

#[cfg(test)]
thread_local! {
    /// Points indexed or scanned on this thread.
    static WORK: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn work(_n: usize) {
    #[cfg(test)]
    WORK.set(WORK.get() + _n);
}

impl SearchTree {
    pub fn new(samples: &[Sample], params: &Search, vg: Option<&Variogram>) -> Self {
        let aniso = metric(params, vg);
        let locs: Vec<Point> = samples.iter().map(|s| s.loc).collect();
        let space = Space::new(aniso, &locs);
        let sectors = Sectors::new(aniso, planar(locs.iter()), params);
        let points: Vec<[f64; 3]> = locs.iter().map(|p| space.project(p)).collect();
        Self {
            index: Grid::new(&points),
            space,
            points,
            locs,
            holes: samples.iter().map(|s| s.hole).collect(),
            values: samples.iter().map(|s| s.value).collect(),
            domains: samples.iter().map(|s| s.domain).collect(),
            params: params.clone(),
            sectors,
        }
    }

    /// `p` in the isotropic search space, where [`SearchTree::distance`] is
    /// the Euclidean norm of the difference.
    pub fn project(&self, p: &Point) -> [f64; 3] {
        self.space.project(p)
    }

    /// Adds a sample; its index is the number of samples before it.
    pub fn add(&mut self, sample: &Sample) {
        if let Some(first) = self.locs.first() {
            self.sectors.planar &= first.2 == sample.loc.2;
        }
        self.space.anchor(&sample.loc);
        let point = self.project(&sample.loc);
        self.points.push(point);
        self.locs.push(sample.loc);
        self.holes.push(sample.hole);
        self.values.push(sample.value);
        self.domains.push(sample.domain);
        self.index.add(&self.points);
    }

    /// Linear map to the isotropic search space: the search distance
    /// between two points is the norm of their difference mapped by it.
    pub fn frame(&self) -> &Matrix3<f64> {
        &self.space.frame
    }

    /// Distance from `a` to `b` in the search ellipsoid, as the search
    /// measures it.
    pub fn distance(&self, a: &Point, b: &Point) -> f64 {
        self.space.distance(a, b)
    }

    pub fn len(&self) -> usize {
        self.locs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.locs.is_empty()
    }

    /// Selection by a per-query ellipsoid `local` for a tree built without
    /// anisotropy: every sample in the sphere of `radius` times the longest
    /// axis of `local` is re-ranked by its local distance. `domain` is the target's,
    /// as in [`neighbors_in`].
    pub fn neighbors_within(
        &self,
        target: &Point,
        domain: Option<u32>,
        local: &Anisotropy,
    ) -> Result<Vec<usize>> {
        let params = &self.params;
        let sectors = Sectors::new(Some(local), self.sectors.planar, params);
        if self.is_empty() || params.max_samples == 0 {
            return Selector::new(target, params, &sectors).finish();
        }
        let query = self.project(target);
        let axes = &local.angles;
        let max_axis = axes.major.max(axes.semi).max(axes.minor);
        let reach = params.radius * max_axis;
        let radius2 = reach * reach;

        if self.space.is_identity {
            let mut selector = Selector::new(target, params, &sectors);
            let inv_max = 1.0 / max_axis;
            let local_heap = LOCAL_HEAP.with(|cell| {
                let mut h = cell.take();
                h.clear();
                h
            });
            struct ReturnLocalHeap(LocalHeap);
            impl Drop for ReturnLocalHeap {
                fn drop(&mut self) {
                    let h = std::mem::take(&mut self.0);
                    LOCAL_HEAP.with(|cell| cell.set(h));
                }
            }
            let mut guard = ReturnLocalHeap(local_heap);
            let heap = &mut guard.0;
            let mut group: Vec<usize> = Vec::new();
            let mut at = f64::NAN;
            let mut full = false;
            let mut last_d2 = -1.0f64;
            let mut lb = 0.0f64;

            self.index.nearest(&query, radius2, |d_world2, i| {
                if d_world2 != last_d2 {
                    last_d2 = d_world2;
                    lb = d_world2.sqrt() * inv_max * (1.0 - 1e-9);
                    while let Some(&Reverse((bits, j))) = heap.peek() {
                        let d = f64::from_bits(bits);
                        if d >= lb {
                            break;
                        }
                        heap.pop();
                        if domain.is_none() {
                            if selector.offer(
                                j as usize,
                                &self.locs[j as usize],
                                self.holes[j as usize],
                            ) {
                                full = true;
                                return true;
                            }
                        } else {
                            if d != at && !group.is_empty() {
                                full =
                                    self.offer_admitted(&mut group, target, domain, &mut selector);
                                if full {
                                    return true;
                                }
                            }
                            at = d;
                            group.push(j as usize);
                        }
                    }
                    if domain.is_some() && !group.is_empty() && at < lb {
                        full = self.offer_admitted(&mut group, target, domain, &mut selector);
                        if full {
                            return true;
                        }
                    }
                }
                let d = local.lag(target, &self.locs[i]);
                if d <= params.radius && self.admits(target, domain, i, d) {
                    heap.push(Reverse((d.to_bits(), i as u32)));
                }
                false
            });
            if !full {
                while let Some(Reverse((bits, j))) = heap.pop() {
                    let d = f64::from_bits(bits);
                    if domain.is_none() {
                        if selector.offer(
                            j as usize,
                            &self.locs[j as usize],
                            self.holes[j as usize],
                        ) {
                            full = true;
                            break;
                        }
                    } else {
                        if d != at && !group.is_empty() {
                            full = self.offer_admitted(&mut group, target, domain, &mut selector);
                            if full {
                                break;
                            }
                        }
                        at = d;
                        group.push(j as usize);
                    }
                }
                if !full && domain.is_some() && !group.is_empty() {
                    self.offer_admitted(&mut group, target, domain, &mut selector);
                }
            }
            return selector.finish();
        }

        let mut near = vec![];
        self.index.within(&query, radius2, |_, i| {
            near.push(i);
            false
        });
        let mut found: Vec<(f64, usize)> = near
            .into_iter()
            .map(|i| (local.lag(target, &self.locs[i]), i))
            .filter(|&(d, i)| d <= params.radius && self.admits(target, domain, i, d))
            .collect();
        found.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let ordered = self.one_per_location(found.into_iter().map(|f| f.1), domain);
        select(
            target,
            ordered,
            |i| self.locs[i],
            |i| self.holes[i],
            params,
            &sectors,
        )
    }

    fn offer_admitted(
        &self,
        group: &mut Vec<usize>,
        _target: &Point,
        domain: Option<u32>,
        selector: &mut Selector,
    ) -> bool {
        if group.len() == 1 || domain.is_none() {
            for i in group.drain(..) {
                if selector.offer(i, &self.locs[i], self.holes[i]) {
                    return true;
                }
            }
            return false;
        }
        let admitted: Vec<usize> = std::mem::take(group);
        for i in self.one_per_location(admitted, domain) {
            if selector.offer(i, &self.locs[i], self.holes[i]) {
                return true;
            }
        }
        false
    }

    fn admits(&self, target: &Point, domain: Option<u32>, i: usize, distance: f64) -> bool {
        self.params.admits(
            target,
            domain,
            &self.locs[i],
            self.values[i],
            self.domains[i],
            distance,
        )
    }

    /// The threshold when sample `i` is capped for `target` by a clamping
    /// restriction; `local` is the ellipsoid of
    /// [`SearchTree::neighbors_within`], if searched so.
    pub fn cap(&self, target: &Point, local: Option<&Anisotropy>, i: usize) -> Option<f64> {
        if !self.params.clamps() {
            return None;
        }
        let loc = &self.locs[i];
        let d = local.map_or_else(|| self.distance(target, loc), |a| a.lag(target, loc));
        self.params.cap(target, loc, self.values[i], d)
    }

    /// The samples at `chosen` for `target`, their values capped by a
    /// clamping restriction; `samples` are those the tree was built from.
    pub fn take(
        &self,
        target: &Point,
        local: Option<&Anisotropy>,
        chosen: &[usize],
        samples: &[Sample],
    ) -> Vec<Sample> {
        chosen
            .iter()
            .map(|&i| {
                let mut s = samples[i].clone();
                if let Some(t) = self.cap(target, local, i) {
                    s.value = t;
                }
                s
            })
            .collect()
    }

    fn one_per_location(
        &self,
        ordered: impl IntoIterator<Item = usize>,
        domain: Option<u32>,
    ) -> Vec<usize> {
        one_per_location(ordered, |i| self.locs[i], |i| self.domains[i], domain)
    }

    /// `chosen` round-robin over the sectors around `target`, each sector in
    /// selection order, so every leading part stays balanced; unchanged
    /// unless the search is calibrated and balances octants or sectors. `local` is the
    /// ellipsoid of [`SearchTree::neighbors_within`], if searched so.
    pub fn balanced(
        &self,
        target: &Point,
        local: Option<&Anisotropy>,
        chosen: Vec<usize>,
    ) -> Vec<usize> {
        if !self.params.balances() || self.params.calibration.is_none() {
            return chosen;
        }
        let sectors = local.map_or(self.sectors, |a| {
            Sectors::new(Some(a), self.sectors.planar, &self.params)
        });
        let mut seen = vec![0usize; sectors.count()];
        let mut ranked: Vec<(usize, usize)> = chosen
            .into_iter()
            .map(|i| {
                let o = sectors.of(target, &self.locs[i]);
                seen[o] += 1;
                (seen[o], i)
            })
            .collect();
        ranked.sort_by_key(|r| r.0);
        ranked.into_iter().map(|r| r.1).collect()
    }

    /// Same selection as [`neighbors`] over the indexed samples.
    pub fn neighbors(&self, target: &Point) -> Result<Vec<usize>> {
        self.neighbors_in(target, None)
    }

    /// Same selection as [`neighbors_in`] over the indexed samples.
    pub fn neighbors_in(&self, target: &Point, domain: Option<u32>) -> Result<Vec<usize>> {
        self.neighbors_around(target, domain, None)
    }

    /// As [`SearchTree::neighbors_in`] with sample `left_out`, if any, taken
    /// out of the indexed samples: the selection equals that of a tree built
    /// without it; for leave-one-out.
    pub fn neighbors_around(
        &self,
        target: &Point,
        domain: Option<u32>,
        left_out: Option<usize>,
    ) -> Result<Vec<usize>> {
        let params = &self.params;
        let mut selector = Selector::new(target, params, &self.sectors);
        if self.is_empty() || params.max_samples == 0 {
            return selector.finish();
        }
        let query = self.project(target);
        let radius2 = params.radius * params.radius;
        if domain.is_none() {
            let needs_admit = params
                .high_grade
                .as_ref()
                .is_some_and(|h| h.mode == HighGradeMode::Drop);
            self.index.nearest(&query, radius2, |d2, i| {
                if Some(i) == left_out {
                    return false;
                }
                if needs_admit && !self.admits(target, None, i, d2.sqrt()) {
                    return false;
                }
                selector.offer(i, &self.locs[i], self.holes[i])
            });
            return selector.finish();
        }
        let mut group: Vec<usize> = vec![];
        let mut at = f64::NAN;
        let mut full = false;
        self.index.nearest(&query, radius2, |d2, i| {
            if d2 != at && !group.is_empty() {
                full = self.offer(&mut group, at, target, domain, left_out, &mut selector);
                if full {
                    return true;
                }
            }
            at = d2;
            group.push(i);
            false
        });
        if !full {
            self.offer(&mut group, at, target, domain, left_out, &mut selector);
        }
        selector.finish()
    }

    /// Offers the samples of `group`, all at squared distance `d2`, that the
    /// search admits, one per location; true once the selection is full.
    fn offer(
        &self,
        group: &mut Vec<usize>,
        d2: f64,
        target: &Point,
        domain: Option<u32>,
        left_out: Option<usize>,
        selector: &mut Selector,
    ) -> bool {
        if group.len() == 1 {
            let i = group.pop().unwrap();
            if Some(i) == left_out || !self.admits(target, domain, i, d2.sqrt()) {
                return false;
            }
            return selector.offer(i, &self.locs[i], self.holes[i]);
        }
        let dist = d2.sqrt();
        let admitted: Vec<usize> = group
            .drain(..)
            .filter(|&i| Some(i) != left_out && self.admits(target, domain, i, dist))
            .collect();
        for i in self.one_per_location(admitted, domain) {
            if selector.offer(i, &self.locs[i], self.holes[i]) {
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn frame_gives_the_search_distance() {
        let samples = vec![Sample::new((0.0, 0.0, 0.0), 1.0)];
        let anisotropy = Anisotropy::new(Angles {
            azimuth: 40.0,
            dip: 10.0,
            rake: 0.0,
            major: 1.0,
            semi: 0.5,
            minor: 0.25,
        })
        .unwrap();
        let search = Search {
            min_samples: 1,
            max_samples: 4,
            radius: 100.0,
            anisotropy: Some(anisotropy),
            ..Default::default()
        };
        let tree = SearchTree::new(&samples, &search, None);
        let (a, b) = ((1.0, 2.0, 3.0), (20.0, -5.0, 9.0));
        let v = Vector3::new(b.0 - a.0, b.1 - a.1, b.2 - a.2);
        assert!(((tree.frame() * v).norm() - tree.distance(&a, &b)).abs() < 1e-9);
    }

    use super::*;
    use variogram::Angles;

    fn tilted(azimuth: f64) -> Variogram {
        Variogram::single(variogram::Model::Spherical, 1.0, 100.0).with_anisotropy(
            variogram::Anisotropy::new(Angles {
                azimuth,
                dip: 0.0,
                rake: 0.0,
                major: 1.0,
                semi: 0.5,
                minor: 0.5,
            })
            .unwrap(),
        )
    }

    #[test]
    fn factors_share_a_search_only_with_the_same_ellipsoid_and_parameters() {
        let plain = Search {
            max_samples: 24,
            radius: 150.0,
            ..Default::default()
        };
        let (north, east) = (tilted(0.0), tilted(90.0));
        let per_hole = Search {
            max_per_hole: Some(4),
            ..plain.clone()
        };
        let groups = neighborhood_groups(&[
            (&plain, Some(&north)),
            (&plain, Some(&east)),
            (&plain, Some(&north)),
            (&per_hole, Some(&north)),
        ]);
        assert_eq!(groups, vec![vec![0, 2], vec![1], vec![3]]);
    }

    #[test]
    fn an_explicit_search_ellipsoid_overrides_the_variograms() {
        let fixed = Search {
            anisotropy: tilted(45.0).anisotropy,
            ..Default::default()
        };
        assert!(same_neighborhood(
            &fixed,
            Some(&tilted(0.0)),
            &fixed,
            Some(&tilted(90.0))
        ));
    }

    #[test]
    fn a_high_grade_restriction_never_shares() {
        let restricted = Search {
            high_grade: Some(HighGrade::new(5.0, 20.0)),
            ..Default::default()
        };
        let vg = tilted(0.0);
        assert!(!same_neighborhood(
            &restricted,
            Some(&vg),
            &restricted,
            Some(&vg)
        ));
    }

    fn s(x: f64, y: f64, z: f64, v: f64, hole: Option<u32>) -> Sample {
        Sample {
            loc: (x, y, z),
            value: v,
            hole,
            error_variance: 0.0,
            domain: None,
        }
    }

    fn params(min_samples: usize, max_samples: usize, radius: f64) -> Search {
        Search {
            min_samples,
            max_samples,
            radius,
            ..Default::default()
        }
    }

    #[test]
    fn max_samples_beyond_the_data_selects_them_all() {
        let samples = vec![s(0.0, 0.0, 0.0, 1.0, None), s(1.0, 0.0, 0.0, 2.0, None)];
        for max_samples in [usize::MAX / 4, 1 << 40, usize::MAX] {
            let search = Search {
                octant: true,
                ..params(1, max_samples, 100.0)
            };
            assert!(search.check().is_ok());
            let tree = SearchTree::new(&samples, &search, None);
            assert_eq!(tree.neighbors(&(0.5, 0.0, 0.0)).unwrap().len(), 2);
            assert_eq!(
                neighbors(&(0.5, 0.0, 0.0), &samples, &search, None)
                    .unwrap()
                    .len(),
                2
            );
        }
    }

    #[test]
    fn selects_nearest_within_radius() {
        let samples = vec![
            s(1.0, 0.0, 0.0, 1.0, None),
            s(2.0, 0.0, 0.0, 2.0, None),
            s(100.0, 0.0, 0.0, 3.0, None),
        ];
        let p = params(1, 2, 10.0);
        let got = neighbors(&(0.0, 0.0, 0.0), &samples, &p, None).unwrap();
        assert_eq!(got, vec![0, 1]);
        let tree = SearchTree::new(&samples, &p, None);
        assert_eq!(tree.neighbors(&(0.0, 0.0, 0.0)).unwrap(), vec![0, 1]);
    }

    #[test]
    fn respects_max_per_hole() {
        let samples = vec![
            s(1.0, 0.0, 0.0, 1.0, Some(1)),
            s(2.0, 0.0, 0.0, 2.0, Some(1)),
            s(3.0, 0.0, 0.0, 3.0, Some(1)),
            s(4.0, 0.0, 0.0, 4.0, Some(2)),
        ];
        let p = Search {
            max_per_hole: Some(2),
            ..params(1, 10, 100.0)
        };
        let got = neighbors(&(0.0, 0.0, 0.0), &samples, &p, None).unwrap();
        assert_eq!(got, vec![0, 1, 3]);
    }

    #[test]
    fn errors_when_too_few() {
        let samples = vec![s(1.0, 0.0, 0.0, 1.0, None)];
        let p = params(5, 10, 100.0);
        assert!(neighbors(&(0.0, 0.0, 0.0), &samples, &p, None).is_err());
        assert!(
            SearchTree::new(&samples, &p, None)
                .neighbors(&(0.0, 0.0, 0.0))
                .is_err()
        );
    }

    #[test]
    fn tree_matches_the_scan() {
        let mut state = 12345u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let samples: Vec<Sample> = (0..3000)
            .map(|i| {
                let loc = (next() * 1000.0, next() * 1000.0, next() * 100.0);
                Sample {
                    loc,
                    value: (i % 10) as f64,
                    hole: Some((i / 20) as u32),
                    error_variance: 0.0,
                    domain: Some(zone(&loc)),
                }
            })
            .collect();
        let aniso = Anisotropy::new(Angles {
            azimuth: 35.0,
            dip: 10.0,
            rake: 0.0,
            major: 1.0,
            semi: 0.4,
            minor: 0.2,
        })
        .unwrap();
        let cases = [
            params(1, 16, 120.0),
            Search {
                octant: true,
                ..params(1, 24, 200.0)
            },
            Search {
                max_per_hole: Some(3),
                high_grade: Some(HighGrade::new(7.0, 40.0)),
                anisotropy: Some(aniso.clone()),
                ..params(1, 12, 150.0)
            },
            Search {
                high_grade: Some(HighGrade {
                    anisotropy: Some(aniso.clone()),
                    ..HighGrade::new(7.0, 60.0)
                }),
                octant: true,
                ..params(1, 16, 150.0)
            },
            Search {
                soft: Some(Soft::All(60.0)),
                anisotropy: Some(aniso),
                ..params(1, 16, 150.0)
            },
            Search {
                soft: Some(Soft::Pairs(vec![SoftPair {
                    target: 1,
                    sample: 2,
                    distance: 80.0,
                }])),
                octant: true,
                high_grade: Some(HighGrade::new(7.0, 40.0)),
                ..params(1, 24, 200.0)
            },
            Search {
                octant: true,
                max_per_octant: Some(2),
                min_sectors: Some(6),
                max_empty_sectors: Some(1),
                max_per_hole: Some(2),
                min_holes: Some(6),
                ..params(1, 24, 60.0)
            },
        ];
        for p in &cases {
            let tree = SearchTree::new(&samples, p, None);
            for _ in 0..200 {
                let t = (next() * 1000.0, next() * 1000.0, next() * 100.0);
                for d in [None, Some(zone(&t))] {
                    assert_eq!(
                        tree.neighbors_in(&t, d).ok(),
                        neighbors_in(&t, d, &samples, p, None).ok()
                    );
                }
            }
        }
    }

    #[test]
    fn tree_matches_the_scan_among_ties_far_from_the_origin() {
        let (x0, y0, z0) = (612_345.0, 7_654_321.0, 850.0);
        let samples: Vec<Sample> = (0..9 * 9 * 12)
            .map(|i| {
                let (a, b, c) = (i % 9, i / 9 % 9, i / 81);
                let loc = (
                    x0 + a as f64 * 10.0,
                    y0 + b as f64 * 10.0,
                    z0 - c as f64 * 2.5,
                );
                s(loc.0, loc.1, loc.2, 0.0, Some((i % 81) as u32))
            })
            .collect();
        let ellipsoid = |azimuth, dip| {
            Anisotropy::new(Angles {
                azimuth,
                dip,
                rake: 0.0,
                major: 1.0,
                semi: 0.5,
                minor: 0.25,
            })
            .unwrap()
        };
        let ellipsoids = [
            None,
            Some(ellipsoid(0.0, 0.0)),
            Some(ellipsoid(90.0, 0.0)),
            Some(ellipsoid(45.0, 30.0)),
        ];
        for anisotropy in ellipsoids {
            for (octant, max_per_hole) in [
                (false, None),
                (true, None),
                (false, Some(2)),
                (true, Some(3)),
            ] {
                for radius in [10.0, 20.0, 25.0, 40.0] {
                    let p = Search {
                        octant,
                        max_per_hole,
                        anisotropy: anisotropy.clone(),
                        ..params(1, 16, radius)
                    };
                    let tree = SearchTree::new(&samples, &p, None);
                    for k in 0..80 {
                        let t = (
                            x0 + (k % 9) as f64 * 5.0,
                            y0 + (k / 9) as f64 * 10.0,
                            z0 - (k % 5) as f64 * 5.0,
                        );
                        assert_eq!(
                            tree.neighbors(&t).ok(),
                            neighbors(&t, &samples, &p, None).ok(),
                            "{t:?} {p:?}"
                        );
                    }
                }
            }
        }
    }

    fn zone(p: &Point) -> u32 {
        ((p.0 + p.1) / 400.0) as u32 % 3
    }

    #[test]
    fn flat_and_duplicate_data_are_searched_exactly() {
        let mut samples: Vec<Sample> = (0..500)
            .map(|i| s((i % 25) as f64 * 3.0, (i / 25) as f64 * 3.0, 0.0, 0.0, None))
            .collect();
        samples.extend((0..100).map(|_| s(10.0, 10.0, 0.0, 0.0, None)));
        let p = params(1, 12, 20.0);
        let tree = SearchTree::new(&samples, &p, None);
        for t in [(5.0, 7.0, 0.0), (30.0, 40.0, 4.0), (10.0, 10.0, 0.0)] {
            let mut a = tree.neighbors(&t).unwrap();
            let mut b = neighbors(&t, &samples, &p, None).unwrap();
            a.sort();
            b.sort();
            assert_eq!(a.len(), b.len());
        }
        let line: Vec<Sample> = (0..200).map(|i| s(0.0, 0.0, i as f64, 0.0, None)).collect();
        let mut tree = SearchTree::new(&line, &p, None);
        assert_eq!(tree.neighbors(&(3.0, 4.0, 50.0)).unwrap()[0], 50);
        tree.add(&s(3.0, 4.0, 50.0, 0.0, None));
        assert_eq!(tree.neighbors(&(3.0, 4.0, 50.0)).unwrap()[0], 200);
    }

    #[test]
    fn a_level_added_among_3d_data_is_searched_exactly() {
        let mut samples: Vec<Sample> = (0..200)
            .map(|i| {
                s(
                    (i * 37 % 101) as f64,
                    (i * 53 % 97) as f64,
                    (i % 9) as f64,
                    0.0,
                    None,
                )
            })
            .collect();
        let p = Search {
            octant: true,
            ..params(1, 16, 30.0)
        };
        let mut tree = SearchTree::new(&samples, &p, None);
        for i in 0..3000 {
            let t = ((i * 7 % 60) as f64, (i / 60) as f64 * 2.0, 4.0);
            if i % 50 == 0 {
                assert_eq!(
                    tree.neighbors(&t).ok(),
                    neighbors(&t, &samples, &p, None).ok()
                );
            }
            let node = s(t.0, t.1, t.2, 0.0, None);
            tree.add(&node);
            samples.push(node);
        }
    }

    fn ellipse(azimuth: f64) -> Anisotropy {
        Anisotropy::new(Angles {
            azimuth,
            dip: 0.0,
            rake: 0.0,
            major: 1.0,
            semi: 0.5,
            minor: 0.5,
        })
        .unwrap()
    }

    #[test]
    fn octants_follow_the_ellipse() {
        let (sa, ca) = 30f64.to_radians().sin_cos();
        let at = |along: f64, across: f64, z: f64| {
            (along * sa + across * ca, along * ca - across * sa, z)
        };
        let o = (0.0, 0.0, 0.0);
        for planar in [false, true] {
            let sectors = Sectors::new(Some(&ellipse(30.0)), planar, &Search::default());
            let z = if planar { 0.0 } else { 1.0 };
            let quadrants = [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)];
            let got =
                quadrants.map(|(along, across)| sectors.of(&o, &at(5.0 * along, 0.5 * across, z)));
            let expected = if planar { [0, 2, 1, 3] } else { [1, 5, 3, 7] };
            assert_eq!(got, expected);
        }
        let samples: Vec<Sample> = [-0.5, 0.5, -0.4, 0.4]
            .iter()
            .zip([4.0, 5.0, 6.0, 7.0])
            .map(|(&across, along)| {
                let (x, y, z) = at(along, across, 0.0);
                s(x, y, z, 0.0, None)
            })
            .chain([s(-20.0, -20.0, 0.0, 0.0, None)])
            .collect();
        let p = Search {
            octant: true,
            anisotropy: Some(ellipse(30.0)),
            ..params(1, 4, 100.0)
        };
        let mut got = neighbors(&o, &samples, &p, None).unwrap();
        got.sort();
        assert_eq!(got, vec![0, 1, 4]);
    }

    #[test]
    fn planar_octants_fill_max_samples() {
        let samples: Vec<Sample> = (0..400)
            .map(|i| s((i % 20) as f64, (i / 20) as f64, 0.0, 0.0, None))
            .collect();
        for anisotropy in [None, Some(ellipse(35.0))] {
            let p = Search {
                octant: true,
                anisotropy,
                ..params(1, 24, 100.0)
            };
            let tree = SearchTree::new(&samples, &p, None);
            let t = (9.3, 10.6, 0.0);
            assert_eq!(neighbors(&t, &samples, &p, None).unwrap().len(), 24);
            assert_eq!(tree.neighbors(&t).unwrap().len(), 24);
        }
    }

    #[test]
    fn unrotated_octants_split_along_the_axes() {
        let old = |t: &Point, s: &Point| {
            (((s.0 >= t.0) as usize) << 2) | (((s.1 >= t.1) as usize) << 1) | (s.2 >= t.2) as usize
        };
        let zero = Anisotropy::new(Angles {
            major: 1.0,
            semi: 0.3,
            minor: 0.1,
            ..ellipse(0.0).angles
        })
        .unwrap();
        let t = (0.0, 0.0, 0.0);
        let p = Search::default();
        for sectors in [
            Sectors::new(None, false, &p),
            Sectors::new(Some(&zero), false, &p),
        ] {
            for i in 0..125 {
                let p = (
                    (i % 5 - 2) as f64,
                    (i / 5 % 5 - 2) as f64,
                    (i / 25 - 2) as f64,
                );
                assert_eq!(sectors.of(&t, &p), old(&t, &p));
            }
        }
    }

    #[test]
    fn octant_selection_is_deterministic() {
        let samples: Vec<Sample> = (0..2000)
            .map(|i| s((i * 37 % 211) as f64, (i * 53 % 197) as f64, 0.0, 0.0, None))
            .collect();
        let p = Search {
            octant: true,
            anisotropy: Some(ellipse(60.0)),
            ..params(1, 16, 60.0)
        };
        let tree = SearchTree::new(&samples, &p, None);
        let run = |threads| {
            use rayon::prelude::*;
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                (0..500)
                    .into_par_iter()
                    .map(|i| {
                        tree.neighbors(&((i % 25) as f64 * 8.1, (i / 25) as f64 * 9.7, 0.0))
                            .ok()
                    })
                    .collect::<Vec<_>>()
            })
        };
        let one = run(1);
        assert_eq!(one, run(4));
    }

    fn sectored(count: usize, max_per_sector: usize) -> Search {
        Search {
            sectors: Some(PlaneSectors {
                count,
                max_per_sector,
            }),
            ..params(1, 100, 100.0)
        }
    }

    #[test]
    fn plane_sectors_turn_from_the_major_axis_and_ignore_the_minor() {
        let (sa, ca) = 30f64.to_radians().sin_cos();
        let at = |along: f64, across: f64, z: f64| {
            (along * sa + across * ca, along * ca - across * sa, z)
        };
        let sectors = Sectors::new(Some(&ellipse(30.0)), false, &sectored(6, 1));
        let o = (0.0, 0.0, 0.0);
        for z in [-3.0, 0.0, 3.0] {
            let got: Vec<usize> = (0..6)
                .map(|k| {
                    let (s, c) = (30.0 + 60.0 * k as f64).to_radians().sin_cos();
                    sectors.of(&o, &at(c, s, z))
                })
                .collect();
            // sector centres, turning one way or the other from the major axis
            let ahead: Vec<usize> = (0..6).collect();
            let back: Vec<usize> = (0..6).rev().collect();
            assert!(got == ahead || got == back, "{got:?}");
        }
    }

    #[test]
    fn plane_sectors_cap_each_sector_with_the_nearest() {
        let samples: Vec<Sample> = (0..4)
            .flat_map(|q| {
                let (s, c) = (45.0 + 90.0 * q as f64).to_radians().sin_cos();
                (1..=3).map(move |r| (r as f64 * s, r as f64 * c))
            })
            .map(|(x, y)| s(x, y, 0.0, 0.0, None))
            .collect();
        let p = sectored(4, 2);
        let o = (0.1, -0.05, 0.0);
        let mut got = neighbors(&o, &samples, &p, None).unwrap();
        got.sort();
        assert_eq!(got, vec![0, 1, 3, 4, 6, 7, 9, 10]);
        let mut tree = SearchTree::new(&samples, &p, None).neighbors(&o).unwrap();
        tree.sort();
        assert_eq!(tree, got);
    }

    #[test]
    fn plane_sectors_exclude_octants_and_need_two() {
        assert!(sectored(4, 2).check().is_ok());
        assert!(sectored(1, 2).check().is_err());
        assert!(sectored(4, 0).check().is_err());
        assert!(sectored(MAX_SECTORS, 1).check().is_ok());
        let err = sectored(1 << 40, 1).check().unwrap_err().to_string();
        assert!(err.contains("count <= 360"), "{err}");
        let both = Search {
            octant: true,
            ..sectored(4, 2)
        };
        assert!(both.check().is_err());
    }

    #[test]
    fn plane_sector_tree_matches_the_scan() {
        let samples: Vec<Sample> = (0..3000)
            .map(|i| {
                s(
                    (i * 37 % 211) as f64,
                    (i * 53 % 197) as f64,
                    (i * 11 % 23) as f64,
                    0.0,
                    Some((i % 300) as u32),
                )
            })
            .collect();
        for (count, cap) in [(4, 3), (6, 2), (8, 4), (12, 1)] {
            let p = Search {
                anisotropy: Some(ellipse(40.0)),
                max_per_hole: Some(2),
                ..sectored(count, cap)
            };
            let tree = SearchTree::new(&samples, &p, None);
            for i in 0..200 {
                let t = ((i % 20) as f64 * 9.3, (i / 20) as f64 * 17.1, 7.5);
                let scan = neighbors(&t, &samples, &p, None).ok();
                assert_eq!(tree.neighbors(&t).ok(), scan);
                assert!(scan.is_some_and(|c| c.len() <= count * cap));
            }
        }
    }

    #[test]
    fn empty_runs_wrap_around_the_sectors() {
        let plane = Sectors::new(None, false, &sectored(6, 1));
        assert_eq!(plane.longest_empty(&[0, 1, 1, 1, 0, 0]), 3);
        assert_eq!(plane.longest_empty(&[1, 0, 1, 0, 1, 0]), 1);
        assert_eq!(plane.longest_empty(&[0; 6]), 6);
        assert_eq!(plane.longest_empty(&[1; 6]), 0);
        let octants = Sectors::new(None, false, &Search::default());
        let mut counts = [1; 8];
        // the upper half turns 7, 3, 1, 5; 5 and 7 are neighbors
        counts[5] = 0;
        counts[7] = 0;
        assert_eq!(octants.longest_empty(&counts), 2);
        // 1 and 0 lie on the same side, but in different halves
        counts = [1; 8];
        counts[1] = 0;
        counts[0] = 0;
        assert_eq!(octants.longest_empty(&counts), 1);
        let quadrants = Sectors::new(None, true, &Search::default());
        assert_eq!(quadrants.longest_empty(&[0, 1, 0, 1]), 2);
        assert_eq!(quadrants.longest_empty(&[0, 0, 1, 1]), 2);
        assert_eq!(quadrants.longest_empty(&[0, 1, 1, 0]), 1);
    }

    /// Samples on a 2D grid east of x = 0, from holes of four samples each.
    fn east() -> Vec<Sample> {
        (0..100)
            .map(|i| {
                let (x, y) = (1.0 + (i % 10) as f64, (i / 10) as f64 - 4.5);
                s(x, y, 0.0, x + y, Some(i / 4))
            })
            .collect()
    }

    #[test]
    fn sector_rules_reject_a_target_with_the_data_on_one_side() {
        let samples = east();
        let rules = |octant, min_sectors, max_empty_sectors| Search {
            octant,
            min_sectors,
            max_empty_sectors,
            ..params(1, 16, 100.0)
        };
        let outside = (-5.0, 0.0, 0.0);
        let inside = (5.2, 0.1, 0.0);
        for (p, at_outside, at_inside) in [
            (rules(true, None, None), true, true),
            (rules(true, Some(2), None), true, true),
            (rules(true, Some(3), None), false, true),
            (rules(true, None, Some(1)), false, true),
            (rules(true, None, Some(2)), true, true),
            (
                Search {
                    min_sectors: Some(4),
                    ..sectored(6, 4)
                },
                false,
                true,
            ),
        ] {
            p.check().unwrap();
            let tree = SearchTree::new(&samples, &p, None);
            for (t, ok) in [(outside, at_outside), (inside, at_inside)] {
                let scan = neighbors(&t, &samples, &p, None);
                assert_eq!(scan.is_ok(), ok, "{t:?} {p:?}");
                assert_eq!(tree.neighbors(&t).ok(), scan.ok());
            }
        }
        let failed = neighbors(&outside, &samples, &rules(true, Some(3), None), None);
        assert!(matches!(failed, Err(EstimError::SearchFailed(m)) if m.contains("sectors")));
    }

    #[test]
    fn kriging_with_sector_and_hole_rules_keeps_ordinary_weights_summing_to_one() {
        let samples = east();
        let vg = Variogram::single(variogram::Model::Spherical, 1.0, 20.0);
        let p = Search {
            octant: true,
            max_per_octant: Some(3),
            min_sectors: Some(3),
            max_empty_sectors: Some(1),
            min_holes: Some(4),
            ..params(4, 12, 100.0)
        };
        p.check().unwrap();
        let tree = SearchTree::new(&samples, &p, None);
        let mut estimated = 0;
        for i in 0..40 {
            let t = ((i % 8) as f64 * 1.7 - 2.0, (i / 8) as f64 * 2.0 - 4.0, 0.0);
            let Ok(chosen) = tree.neighbors(&t) else {
                continue;
            };
            assert!(chosen.len() <= 12);
            let near = tree.take(&t, None, &chosen, &samples);
            let est = crate::krige(crate::Kind::Ordinary, &t, &near, &vg).unwrap();
            let sum: f64 = est.weights.iter().sum();
            assert!((sum - 1.0).abs() < 1e-9, "weights sum {sum}");
            estimated += 1;
        }
        assert!(estimated > 0);
    }

    #[test]
    fn max_per_sector_caps_octants() {
        let samples = east();
        let p = Search {
            octant: true,
            max_per_octant: Some(2),
            ..params(1, 16, 100.0)
        };
        let t = (5.2, 0.1, 0.0);
        let got = neighbors(&t, &samples, &p, None).unwrap();
        assert_eq!(got.len(), 8);
        assert_eq!(
            SearchTree::new(&samples, &p, None).neighbors(&t).unwrap(),
            got
        );
    }

    #[test]
    fn min_holes_rejects_a_target_informed_by_too_few_holes() {
        let samples = east();
        let t = (1.0, -4.5, 0.0);
        let p = |min_holes, max_per_hole| Search {
            min_holes,
            max_per_hole,
            ..params(1, 4, 100.0)
        };
        assert!(neighbors(&t, &samples, &p(Some(2), None), None).is_ok());
        let failed = neighbors(&t, &samples, &p(Some(3), None), None);
        assert!(matches!(failed, Err(EstimError::SearchFailed(m)) if m.contains("holes")));
        assert!(neighbors(&t, &samples, &p(Some(3), Some(1)), None).is_ok());
        let tree = SearchTree::new(&samples, &p(Some(3), None), None);
        assert!(tree.neighbors(&t).is_err());
        let untagged: Vec<Sample> = samples
            .iter()
            .map(|x| Sample {
                hole: None,
                ..x.clone()
            })
            .collect();
        assert!(neighbors(&t, &untagged, &p(Some(4), None), None).is_ok());
    }

    #[test]
    fn rules_are_checked() {
        let ok = |p: Search| p.check().is_ok();
        let octant = Search {
            octant: true,
            ..params(1, 16, 100.0)
        };
        assert!(ok(Search {
            min_sectors: Some(8),
            max_empty_sectors: Some(3),
            max_per_octant: Some(2),
            min_holes: Some(16),
            ..octant.clone()
        }));
        for bad in [
            Search {
                min_sectors: Some(2),
                ..params(1, 16, 100.0)
            },
            Search {
                max_empty_sectors: Some(1),
                ..params(1, 16, 100.0)
            },
            Search {
                max_per_octant: Some(2),
                ..params(1, 16, 100.0)
            },
            Search {
                min_sectors: Some(9),
                ..octant.clone()
            },
            Search {
                min_sectors: Some(0),
                ..octant.clone()
            },
            Search {
                max_empty_sectors: Some(4),
                ..octant.clone()
            },
            Search {
                min_sectors: Some(7),
                ..sectored(6, 2)
            },
            Search {
                max_empty_sectors: Some(6),
                ..sectored(6, 2)
            },
            Search {
                min_holes: Some(17),
                ..octant.clone()
            },
            Search {
                min_holes: Some(0),
                ..octant.clone()
            },
            Search {
                max_samples: 4,
                min_samples: 5,
                ..octant
            },
        ] {
            assert!(!ok(bad.clone()), "{bad:?}");
        }
    }

    #[test]
    fn tree_grows() {
        let p = params(1, 2, 10.0);
        let mut tree = SearchTree::new(&[s(5.0, 0.0, 0.0, 1.0, None)], &p, None);
        tree.add(&s(1.0, 0.0, 0.0, 2.0, None));
        assert_eq!(tree.neighbors(&(0.0, 0.0, 0.0)).unwrap(), vec![1, 0]);
    }

    /// Nodes of one level among 3D data used to rebuild the whole index on
    /// every addition and scan it, quadratic in the number of nodes.
    #[test]
    fn a_level_grown_among_3d_data_is_indexed_in_n_log_n() {
        let data: Vec<Sample> = (0..300)
            .map(|i| {
                let (x, y, z) = (i * 37 % 101, i * 53 % 97, i % 7);
                s(x as f64, y as f64, z as f64, 0.0, None)
            })
            .collect();
        let n = 10_000;
        WORK.set(0);
        let mut tree = SearchTree::new(&data, &params(1, 16, 40.0), None);
        for i in 0..n {
            let loc = ((i % 100) as f64, (i / 100) as f64, 3.5);
            tree.neighbors(&loc).unwrap();
            tree.add(&s(loc.0, loc.1, loc.2, 0.0, None));
        }
        let work = WORK.get();
        assert!(work < 400 * n, "{work} points indexed or scanned");
    }
}
