//! Plurigaussian simulation (PGS) of categorical facies.
//!
//! Simulates facies by thresholding independent latent Gaussian random fields
//! through a **truncation rule**: a partition of the (`Y₁`, …, `Yₙ`) space
//! into boxes, each mapped to a facies. One field reproduces ordered
//! (sequential) facies; more fields reproduce richer contact relationships.
//! A [`Hierarchy`] builds the rule from facies proportions by splitting one
//! field at a time, so facies only touch where the tree lets them.
//!
//! Conditioning is the standard PGS pipeline:
//! 1. each datum's observed facies constrains every field to an interval
//!    (the facies' box on that axis);
//! 2. a Gibbs sweep ([`crate::gibbs`]) draws consistent Gaussian values at the
//!    data honoring those intervals + the spatial correlation;
//! 3. each field is conditioned to those values by turning bands
//!    ([`crate::turning_bands::conditional_gaussian_field`]), or, when a local
//!    anisotropy is given, by sequential Gaussian simulation
//!    ([`crate::sgs::sequential`]) whose search and simple kriging use the
//!    anisotropy of the node;
//! 4. the truncation rule classifies each grid node.

use crate::error::{Result, SimError};
use crate::gibbs::{GibbsParams, GibbsSystem, draw_on_intervals};
use crate::sgs::{self, SgsParams, Space};
use crate::turning_bands::{FieldMachine, TurningBandsParams};
use estimation::lva::LocalAnisotropy;
use estimation::search::Search;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use transforms::normal::{phi, probit};
use variogram::{Anisotropy, Variogram};

const ANY: (f64, f64) = (f64::NEG_INFINITY, f64::INFINITY);

/// A box of the latent Gaussian space mapped to a facies: `bounds[k]` is the
/// `(low, high]` interval of field `k`; fields past `bounds` are unbounded.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Region {
    #[serde(with = "boitata_core::nonfinite")]
    pub bounds: Vec<(f64, f64)>,
    pub facies: usize,
}

impl Region {
    fn bound(&self, field: usize) -> (f64, f64) {
        self.bounds.get(field).copied().unwrap_or(ANY)
    }

    fn contains(&self, y: &[f64]) -> bool {
        self.bounds
            .iter()
            .zip(y)
            .all(|(&(lo, hi), &v)| v > lo && v <= hi)
    }
}

/// A truncation rule: regions that partition the Gaussian space.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TruncationRule {
    pub regions: Vec<Region>,
}

impl TruncationRule {
    /// Ordered single-field rule from facies **proportions** (summing to 1): the
    /// `Y₁` axis is cut at the cumulative Gaussian quantiles.
    pub fn from_proportions(proportions: &[f64]) -> Self {
        let order = Hierarchy::Split {
            field: 0,
            children: (0..proportions.len()).map(Hierarchy::Facies).collect(),
        };
        order.rule(proportions)
    }

    /// Number of latent fields the rule thresholds.
    pub fn fields(&self) -> usize {
        self.regions
            .iter()
            .map(|r| r.bounds.len())
            .max()
            .unwrap_or(0)
    }

    /// Facies at a point of the Gaussian space; falls back to the first
    /// region if uncovered.
    pub fn classify(&self, y: &[f64]) -> usize {
        self.regions
            .iter()
            .find(|r| r.contains(y))
            .or(self.regions.first())
            .map_or(0, |r| r.facies)
    }

    /// Per-field intervals a facies imposes: the bounding box over all regions
    /// mapping to that facies; unconstrained for an unknown facies.
    pub(crate) fn facies_intervals(&self, facies: usize, fields: usize) -> Vec<(f64, f64)> {
        let mut out = vec![(f64::INFINITY, f64::NEG_INFINITY); fields];
        let mut found = false;
        for r in self.regions.iter().filter(|r| r.facies == facies) {
            found = true;
            for (k, b) in out.iter_mut().enumerate() {
                let (lo, hi) = r.bound(k);
                *b = (b.0.min(lo), b.1.max(hi));
            }
        }
        if found { out } else { vec![ANY; fields] }
    }
}

/// A hierarchical truncation rule: each split cuts one latent field into
/// ordered slices, one per child, sized by the facies proportions below it.
/// Facies under different children of a split touch only across that cut.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Hierarchy {
    Facies(usize),
    Split {
        field: usize,
        children: Vec<Hierarchy>,
    },
}

impl Hierarchy {
    /// Checks the tree holds every facies `0..k` exactly once, splits only
    /// fields below `fields`, and every split has children.
    pub fn validate(&self, k: usize, fields: usize) -> Result<()> {
        let mut seen = vec![false; k];
        self.check(&mut seen, fields)?;
        if seen.iter().all(|&s| s) {
            Ok(())
        } else {
            Err(invalid("the rule must hold every facies once"))
        }
    }

    fn check(&self, seen: &mut [bool], fields: usize) -> Result<()> {
        match self {
            Self::Facies(f) => match seen.get_mut(*f) {
                Some(s) if !*s => {
                    *s = true;
                    Ok(())
                }
                Some(_) => Err(invalid(format!("facies {f} appears twice in the rule"))),
                None => Err(invalid(format!("facies {f} has no proportion"))),
            },
            Self::Split { field, children } => {
                if *field >= fields {
                    return Err(invalid(format!(
                        "the rule splits field {field} of {fields}"
                    )));
                }
                if children.is_empty() {
                    return Err(invalid("a split needs children"));
                }
                children.iter().try_for_each(|c| c.check(seen, fields))
            }
        }
    }

    fn mass(&self, proportions: &[f64]) -> f64 {
        match self {
            Self::Facies(f) => proportions.get(*f).copied().unwrap_or(0.0),
            Self::Split { children, .. } => children.iter().map(|c| c.mass(proportions)).sum(),
        }
    }

    /// Latent fields the tree splits.
    pub fn fields(&self) -> usize {
        match self {
            Self::Facies(_) => 0,
            Self::Split { field, children } => children
                .iter()
                .map(Self::fields)
                .fold(field + 1, usize::max),
        }
    }

    /// Box rule reproducing `proportions` with independent standard fields:
    /// each child takes its share of the parent's probability along the split
    /// field.
    pub fn rule(&self, proportions: &[f64]) -> TruncationRule {
        let mut regions = vec![];
        let mut cell = vec![(0.0, 1.0); self.fields()];
        self.boxes(proportions, &mut cell, &mut regions);
        TruncationRule { regions }
    }

    fn boxes(&self, proportions: &[f64], cell: &mut [(f64, f64)], out: &mut Vec<Region>) {
        match self {
            Self::Facies(f) => out.push(Region {
                bounds: cell
                    .iter()
                    .map(|&(a, b)| (quantile(a), quantile(b)))
                    .collect(),
                facies: *f,
            }),
            Self::Split { field, children } => {
                let whole = cell[*field];
                for (child, slice) in children.iter().zip(slices(children, proportions, whole)) {
                    cell[*field] = slice;
                    child.boxes(proportions, cell, out);
                }
                cell[*field] = whole;
            }
        }
    }

    /// Facies at a point `y` of the Gaussian space under `proportions`; the
    /// same as `self.rule(proportions).classify(y)` without building the rule.
    pub fn classify(&self, y: &[f64], proportions: &[f64]) -> usize {
        let mut cell = vec![(0.0, 1.0); y.len()];
        let mut node = self;
        loop {
            match node {
                Self::Facies(f) => return *f,
                Self::Split { field, children } => {
                    let u = phi(y[*field]);
                    let parts = slices(children, proportions, cell[*field]);
                    let last = children.len() - 1;
                    let i = parts.iter().position(|s| u <= s.1).unwrap_or(last);
                    cell[*field] = parts[i];
                    node = &children[i];
                }
            }
        }
    }
}

/// The probability interval `(a, b)` of a split field cut into one slice per
/// child, sized by the child's mass (equal slices when all are empty).
fn slices(children: &[Hierarchy], proportions: &[f64], (a, b): (f64, f64)) -> Vec<(f64, f64)> {
    let masses: Vec<f64> = children.iter().map(|c| c.mass(proportions)).collect();
    let total: f64 = masses.iter().sum();
    let n = children.len();
    let mut cum = 0.0;
    let mut out = Vec::with_capacity(n);
    for (i, m) in masses.iter().enumerate() {
        let share = |c: f64| if total > 0.0 { c / total } else { c / n as f64 };
        let lo = a + (b - a) * share(cum);
        cum += if total > 0.0 { *m } else { 1.0 };
        let hi = if i + 1 == n {
            b
        } else {
            a + (b - a) * share(cum)
        };
        out.push((lo, hi));
    }
    out
}

fn quantile(p: f64) -> f64 {
    match p {
        p if p <= 0.0 => f64::NEG_INFINITY,
        p if p >= 1.0 => f64::INFINITY,
        p => probit(p),
    }
}

fn invalid(msg: impl Into<String>) -> SimError {
    SimError::InvalidParameters(msg.into())
}

/// `P(Y ≤ x, Y' ≤ y)` for standard normals of correlation `rho`, from
/// `Φ(x)Φ(y) + (1/2π)∫₀^asin ρ exp(−(x² − 2xy·sin θ + y²) / (2cos²θ)) dθ`.
fn cdf2(x: f64, y: f64, rho: f64) -> f64 {
    let base = phi(x) * phi(y);
    if !x.is_finite() || !y.is_finite() || rho == 0.0 {
        return base;
    }
    let top = rho.clamp(-1.0 + 1e-12, 1.0).asin();
    // x² − 2xy·s + y² = (x − y)² + 2xy(1 − s), and 1 − s = cos²θ / (1 + s).
    let f = |t: f64| {
        let (s, c) = t.sin_cos();
        let gap = (x - y).powi(2);
        let apart = if gap == 0.0 { 0.0 } else { gap / (2.0 * c * c) };
        (-(apart + x * y / (1.0 + s))).exp()
    };
    const N: usize = 64;
    let h = top / N as f64;
    let simpson: f64 = (0..=N)
        .map(|i| {
            let w = if i == 0 || i == N {
                1.0
            } else if i % 2 == 1 {
                4.0
            } else {
                2.0
            };
            w * f(i as f64 * h)
        })
        .sum();
    base + simpson * h / 3.0 / (2.0 * std::f64::consts::PI)
}

/// `P(Y ∈ (a, b], Y' ∈ (c, d])` for standard normals of correlation `rho`.
fn bivariate((a, b): (f64, f64), (c, d): (f64, f64), rho: f64) -> f64 {
    (cdf2(b, d, rho) - cdf2(a, d, rho) - cdf2(b, c, rho) + cdf2(a, c, rho)).max(0.0)
}

impl TruncationRule {
    /// Indicator semivariogram `pᶠ − P(facies f at x and at x + h)` of each
    /// facies `0..k`, when latent field `j` correlates by `rho[j]` over `h`.
    pub fn indicator_gammas(&self, rho: &[f64], k: usize) -> Vec<f64> {
        let mut out = vec![0.0; k];
        for r in &self.regions {
            if r.facies >= k {
                continue;
            }
            let mass: f64 = (0..rho.len())
                .map(|j| {
                    let (lo, hi) = r.bound(j);
                    phi(hi) - phi(lo)
                })
                .product();
            out[r.facies] += mass;
            for s in self.regions.iter().filter(|s| s.facies == r.facies) {
                let both: f64 = rho
                    .iter()
                    .enumerate()
                    .map(|(j, &c)| bivariate(r.bound(j), s.bound(j), c))
                    .product();
                out[r.facies] -= both;
            }
        }
        out
    }
}

/// Latent variograms whose ranges are rescaled, one factor per field, so the
/// indicator semivariograms the `rule` implies match `experimental`, one
/// omnidirectional indicator semivariogram per facies (`None` to skip one),
/// weighted by pair counts.
pub fn fit_latent(
    rule: &TruncationRule,
    variograms: &[Variogram],
    experimental: &[Option<&variogram::Experimental>],
) -> Result<Vec<Variogram>> {
    if variograms.is_empty() || rule.fields() > variograms.len() {
        return Err(invalid("one variogram per latent field"));
    }
    // Points grouped by lag, as every facies' indicators share their pairs.
    let mut lags: Vec<(f64, Vec<(usize, f64, f64)>)> = vec![];
    for (f, e) in experimental.iter().enumerate() {
        let Some(e) = e else { continue };
        for i in 0..e.lags.len().min(e.gammas.len()).min(e.counts.len()) {
            let (h, g, w) = (e.lags[i], e.gammas[i], e.counts[i] as f64);
            if w <= 0.0 || !g.is_finite() || !h.is_finite() {
                continue;
            }
            match lags.iter_mut().find(|l| l.0 == h) {
                Some(l) => l.1.push((f, g, w)),
                None => lags.push((h, vec![(f, g, w)])),
            }
        }
    }
    if lags.is_empty() {
        return Err(SimError::InsufficientData(
            "no experimental indicator semivariogram to fit".into(),
        ));
    }
    let k = experimental.len();
    let scaled = |vg: &Variogram, s: f64| {
        let mut v = vg.clone();
        v.structures.iter_mut().for_each(|st| st.range *= s);
        v
    };
    let misfit = |scales: &[f64]| -> f64 {
        let fitted: Vec<Variogram> = variograms
            .iter()
            .zip(scales)
            .map(|(v, &s)| scaled(v, s))
            .collect();
        lags.iter()
            .map(|(h, points)| {
                let rho: Vec<f64> = fitted.iter().map(|v| v.cov(*h) / v.total_sill()).collect();
                let model = rule.indicator_gammas(&rho, k);
                points
                    .iter()
                    .map(|&(f, g, w)| w * (model[f] - g).powi(2))
                    .sum::<f64>()
            })
            .sum()
    };
    // Coordinate descent on log-scales: a coarse scan, then golden section.
    const SCAN: usize = 24;
    let (lo, hi) = (0.02f64.ln(), 50f64.ln());
    let mut logs = vec![0.0; variograms.len()];
    for _ in 0..3 {
        for j in 0..logs.len() {
            let mut at = |t: f64| {
                logs[j] = t;
                misfit(&logs.iter().map(|l| l.exp()).collect::<Vec<_>>())
            };
            let grid: Vec<f64> = (0..=SCAN)
                .map(|i| lo + (hi - lo) * i as f64 / SCAN as f64)
                .collect();
            let values: Vec<f64> = grid.iter().map(|&t| at(t)).collect();
            let best = (0..=SCAN)
                .min_by(|&a, &b| values[a].total_cmp(&values[b]))
                .unwrap_or(0);
            let (mut a, mut b) = (grid[best.saturating_sub(1)], grid[(best + 1).min(SCAN)]);
            let r = (5f64.sqrt() - 1.0) / 2.0;
            for _ in 0..30 {
                let (c, d) = (b - r * (b - a), a + r * (b - a));
                if at(c) < at(d) {
                    b = d;
                } else {
                    a = c;
                }
            }
            logs[j] = (a + b) / 2.0;
        }
    }
    Ok(variograms
        .iter()
        .zip(&logs)
        .map(|(v, l)| scaled(v, l.exp()))
        .collect())
}

/// PGS parameters.
#[derive(Debug, Clone)]
pub struct PgsParams {
    pub bands: TurningBandsParams,
    pub gibbs: GibbsParams,
    pub seed: u64,
}

impl Default for PgsParams {
    fn default() -> Self {
        Self {
            bands: TurningBandsParams::default(),
            gibbs: GibbsParams::default(),
            seed: 1,
        }
    }
}

/// Conditional plurigaussian simulation: facies index per grid node.
///
/// `data_facies` are the observed facies at `data_locs`. `variograms` are the
/// (unit-sill) Gaussian variograms of the independent latent fields, one per
/// field the rule thresholds.
pub fn plurigaussian(
    data_locs: &[(f64, f64, f64)],
    data_facies: &[usize],
    grid: &[(f64, f64, f64)],
    variograms: &[Variogram],
    rule: &TruncationRule,
    params: &PgsParams,
) -> Result<Vec<usize>> {
    check(
        data_locs.len(),
        data_facies.len(),
        variograms.len(),
        rule.fields(),
    )?;
    LatentFields::new(data_locs, grid, variograms, &params.bands)?.categories(
        data_facies,
        grid,
        rule,
        params,
    )
}

/// Plurigaussian simulation with locally varying proportions: the thresholds
/// of `hierarchy` follow `data_proportions` at each datum and
/// `grid_proportions` at each node, one row of facies proportions each.
#[allow(clippy::too_many_arguments)]
pub fn plurigaussian_local(
    data_locs: &[(f64, f64, f64)],
    data_facies: &[usize],
    grid: &[(f64, f64, f64)],
    variograms: &[Variogram],
    hierarchy: &Hierarchy,
    data_proportions: &[Vec<f64>],
    grid_proportions: &[Vec<f64>],
    params: &PgsParams,
) -> Result<Vec<usize>> {
    check(
        data_locs.len(),
        data_facies.len(),
        variograms.len(),
        hierarchy.fields(),
    )?;
    LatentFields::new(data_locs, grid, variograms, &params.bands)?.categories_local(
        data_facies,
        grid,
        hierarchy,
        data_proportions,
        grid_proportions,
        params,
    )
}

fn check(n_data: usize, n_facies: usize, n_variograms: usize, fields: usize) -> Result<()> {
    if n_data != n_facies {
        return Err(invalid("data length mismatch"));
    }
    if n_data == 0 {
        return Err(SimError::InsufficientData("no conditioning data".into()));
    }
    if n_variograms == 0 || fields > n_variograms {
        return Err(invalid(format!(
            "the rule thresholds {fields} fields but {n_variograms} variograms were given"
        )));
    }
    Ok(())
}

fn same_variogram(a: &Variogram, b: &Variogram) -> bool {
    a.nugget == b.nugget
        && a.structures == b.structures
        && match (&a.anisotropy, &b.anisotropy) {
            (None, None) => true,
            (Some(x), Some(y)) => x.angles == y.angles,
            _ => false,
        }
}

/// Latent fields of one plurigaussian model, factored once for every
/// realization on the grid given to [`LatentFields::new`].
///
/// The Gibbs precision and, without local anisotropy, the turning-band layout
/// depend only on the data locations, that grid and the variograms. The band
/// count and the search are those of `new`; each draw uses its own seed and
/// Gibbs settings. With local anisotropy, each draw simulates the latent
/// fields sequentially from the Gibbs values.
#[doc(hidden)]
pub struct LatentFields {
    systems: Vec<GibbsSystem>,
    machines: Vec<FieldMachine>,
    /// Field index to shared variogram.
    which: Vec<usize>,
    n_data: usize,
    n_fields: usize,
    nodes: usize,
    local: Option<PreparedLocal>,
}

/// Sequential latent engine: Gibbs at the data, then one SGS per field.
struct PreparedLocal {
    locs: Vec<(f64, f64, f64)>,
    /// One variogram per Gibbs system, in `systems` order.
    variograms: Vec<Variogram>,
    /// One anisotropy per grid node.
    anisotropy: LocalAnisotropy,
    search: Search,
}

impl LatentFields {
    pub fn new(
        data_locs: &[(f64, f64, f64)],
        grid: &[(f64, f64, f64)],
        variograms: &[Variogram],
        bands: &TurningBandsParams,
    ) -> Result<Self> {
        if data_locs.is_empty() {
            return Err(SimError::InsufficientData("no conditioning data".into()));
        }
        if variograms.is_empty() {
            return Err(invalid(
                "the rule thresholds 0 fields but 0 variograms were given",
            ));
        }
        if grid.is_empty() {
            return Ok(Self {
                systems: vec![],
                machines: vec![],
                which: vec![],
                n_data: data_locs.len(),
                n_fields: variograms.len(),
                nodes: 0,
                local: None,
            });
        }
        let mut systems = Vec::new();
        let mut machines = Vec::new();
        let mut reps: Vec<&Variogram> = Vec::new();
        let mut which = Vec::with_capacity(variograms.len());
        for vg in variograms {
            let group = reps.iter().position(|r| same_variogram(r, vg));
            let group = match group {
                Some(group) => group,
                None => {
                    systems.push(GibbsSystem::new(data_locs, vg)?);
                    machines.push(FieldMachine::new(data_locs, grid, vg, bands)?);
                    reps.push(vg);
                    reps.len() - 1
                }
            };
            which.push(group);
        }
        Ok(Self {
            systems,
            machines,
            which,
            n_data: data_locs.len(),
            n_fields: variograms.len(),
            nodes: grid.len(),
            local: None,
        })
    }

    /// As [`Self::new`], for a local anisotropy with one entry per grid node.
    ///
    /// Each latent field is a sequential Gaussian simulation conditioned on
    /// the Gibbs sample. The covariance between two data is the average of
    /// the variogram covariances in each datum's anisotropy, and a node's
    /// search and simple kriging use that node's anisotropy. A datum takes
    /// the anisotropy of the nearest grid node.
    pub fn with_anisotropy(
        data_locs: &[(f64, f64, f64)],
        grid: &[(f64, f64, f64)],
        variograms: &[Variogram],
        bands: &TurningBandsParams,
        local: &LocalAnisotropy,
    ) -> Result<Self> {
        if data_locs.is_empty() {
            return Err(SimError::InsufficientData("no conditioning data".into()));
        }
        if variograms.is_empty() {
            return Err(invalid(
                "the rule thresholds 0 fields but 0 variograms were given",
            ));
        }
        if local.len() != grid.len() {
            return Err(invalid("one local anisotropy per grid node"));
        }
        if grid.is_empty() {
            return Ok(Self {
                systems: vec![],
                machines: vec![],
                which: vec![],
                n_data: data_locs.len(),
                n_fields: variograms.len(),
                nodes: 0,
                local: None,
            });
        }
        let at_data = local.at(data_locs);
        let data_aniso: Vec<Anisotropy> = (0..data_locs.len())
            .map(|i| at_data.anisotropy(i))
            .collect();
        let mut systems = Vec::new();
        let mut reps = Vec::new();
        let mut which = Vec::with_capacity(variograms.len());
        for vg in variograms {
            let group = reps.iter().position(|r| same_variogram(r, vg));
            let group = match group {
                Some(group) => group,
                None => {
                    systems.push(GibbsSystem::with_anisotropy(data_locs, vg, &data_aniso)?);
                    reps.push(vg.clone());
                    reps.len() - 1
                }
            };
            which.push(group);
        }
        Ok(Self {
            systems,
            machines: vec![],
            which,
            n_data: data_locs.len(),
            n_fields: variograms.len(),
            nodes: grid.len(),
            local: Some(PreparedLocal {
                locs: data_locs.to_vec(),
                variograms: reps,
                anisotropy: local.clone(),
                search: bands.search.clone(),
            }),
        })
    }

    /// Facies at `grid` through `rule`. `grid` is the one given to [`Self::new`].
    pub fn categories(
        &self,
        data_facies: &[usize],
        grid: &[(f64, f64, f64)],
        rule: &TruncationRule,
        params: &PgsParams,
    ) -> Result<Vec<usize>> {
        check(self.n_data, data_facies.len(), self.n_fields, rule.fields())?;
        if grid.is_empty() {
            return Ok(vec![]);
        }
        self.same_grid(grid)?;
        let multi = data_facies
            .iter()
            .any(|&f| rule.regions.iter().filter(|r| r.facies == f).count() > 1);
        if multi {
            let boxes: Vec<Vec<Vec<(f64, f64)>>> = data_facies
                .iter()
                .map(|&f| facies_boxes(rule, f, self.n_fields))
                .collect();
            let values = self.values_in_regions(&boxes, grid, params)?;
            return Ok(values.iter().map(|y| rule.classify(y)).collect());
        }
        let intervals: Vec<Vec<(f64, f64)>> = data_facies
            .iter()
            .map(|&f| rule.facies_intervals(f, self.n_fields))
            .collect();
        let values = self.values(&intervals, grid, params)?;
        Ok(values.iter().map(|y| rule.classify(y)).collect())
    }

    /// Facies at `grid` through `hierarchy` and the local proportions.
    #[allow(clippy::too_many_arguments)]
    pub fn categories_local(
        &self,
        data_facies: &[usize],
        grid: &[(f64, f64, f64)],
        hierarchy: &Hierarchy,
        data_proportions: &[Vec<f64>],
        grid_proportions: &[Vec<f64>],
        params: &PgsParams,
    ) -> Result<Vec<usize>> {
        check(
            self.n_data,
            data_facies.len(),
            self.n_fields,
            hierarchy.fields(),
        )?;
        if data_proportions.len() != self.n_data || grid_proportions.len() != grid.len() {
            return Err(invalid("one row of proportions per datum and per node"));
        }
        if grid.is_empty() {
            return Ok(vec![]);
        }
        self.same_grid(grid)?;
        let intervals: Vec<Vec<(f64, f64)>> = data_facies
            .iter()
            .zip(data_proportions)
            .map(|(&f, p)| hierarchy.rule(p).facies_intervals(f, self.n_fields))
            .collect();
        let values = self.values(&intervals, grid, params)?;
        Ok(values
            .iter()
            .zip(grid_proportions)
            .map(|(y, p)| hierarchy.classify(y, p))
            .collect())
    }

    fn same_grid(&self, grid: &[(f64, f64, f64)]) -> Result<()> {
        if grid.len() == self.nodes {
            Ok(())
        } else {
            Err(invalid("grid does not match the prepared fields"))
        }
    }

    /// Latent Gaussian values at every node, one per field, conditioned by Gibbs
    /// draws at the data within their facies `intervals`.
    fn values(
        &self,
        intervals: &[Vec<(f64, f64)>],
        grid: &[(f64, f64, f64)],
        params: &PgsParams,
    ) -> Result<Vec<Vec<f64>>> {
        if let Some(local) = &self.local {
            return values_local(local, &self.systems, &self.which, intervals, grid, params);
        }
        let draws: Result<Vec<Vec<f64>>> = self
            .which
            .par_iter()
            .enumerate()
            .map(|(k, &model)| {
                let bounds: Vec<(f64, f64)> = intervals.iter().map(|b| b[k]).collect();
                let g = GibbsParams {
                    seed: boitata_core::rng::realization_seed(params.seed, 2 * k as u64),
                    ..params.gibbs.clone()
                };
                self.systems[model].sample(&bounds, &g)
            })
            .collect();
        let mut draws = draws?;
        // A facies interval is (lo, hi]. Gibbs clamps onto [lo, hi], so a draw
        // can sit on lo and classify as the previous facies.
        for (k, draw) in draws.iter_mut().enumerate() {
            for (y, row) in draw.iter_mut().zip(intervals) {
                *y = open_interval(*y, row[k]);
            }
        }
        let mut rng = StdRng::seed_from_u64(params.seed);
        let mut values = vec![Vec::with_capacity(self.which.len()); grid.len()];
        for (k, &model) in self.which.iter().enumerate() {
            let field = self.machines[model].realize(&draws[k], grid, &mut rng)?;
            for (v, y) in values.iter_mut().zip(field) {
                v.push(y);
            }
        }
        Ok(values)
    }

    /// As [`Self::values`], when a facies is a union of regions rather than one box.
    /// Each field's full conditional is truncated to the slice of that union
    /// given the other fields at the same datum.
    fn values_in_regions(
        &self,
        boxes: &[Vec<Vec<(f64, f64)>>],
        grid: &[(f64, f64, f64)],
        params: &PgsParams,
    ) -> Result<Vec<Vec<f64>>> {
        let draws = gibbs_in_regions(&self.systems, &self.which, boxes, &params.gibbs);
        if let Some(local) = &self.local {
            let mut values = vec![Vec::with_capacity(self.which.len()); grid.len()];
            for (k, &model) in self.which.iter().enumerate() {
                let field = latent_field(
                    &local.locs,
                    &draws[k],
                    grid,
                    &local.variograms[model],
                    &local.search,
                    &local.anisotropy,
                    boitata_core::rng::realization_seed(params.seed, 2 * k as u64 + 1),
                )?;
                for (v, y) in values.iter_mut().zip(field) {
                    v.push(y);
                }
            }
            return Ok(values);
        }
        let mut rng = StdRng::seed_from_u64(params.seed);
        let mut values = vec![Vec::with_capacity(self.which.len()); grid.len()];
        for (k, &model) in self.which.iter().enumerate() {
            let field = self.machines[model].realize(&draws[k], grid, &mut rng)?;
            for (v, y) in values.iter_mut().zip(field) {
                v.push(y);
            }
        }
        Ok(values)
    }
}

/// Gibbs values at the data, then sequential Gaussian simulation. The values
/// are already standard normal, so the kriging space leaves them as they are.
fn values_local(
    local: &PreparedLocal,
    systems: &[GibbsSystem],
    which: &[usize],
    intervals: &[Vec<(f64, f64)>],
    grid: &[(f64, f64, f64)],
    params: &PgsParams,
) -> Result<Vec<Vec<f64>>> {
    let mut values = vec![Vec::with_capacity(which.len()); grid.len()];
    for (k, &model) in which.iter().enumerate() {
        let bounds: Vec<(f64, f64)> = intervals.iter().map(|b| b[k]).collect();
        let g = GibbsParams {
            seed: boitata_core::rng::realization_seed(params.seed, 2 * k as u64),
            ..params.gibbs.clone()
        };
        let mut at_data = systems[model].sample(&bounds, &g)?;
        // A facies interval is (lo, hi]. Gibbs clamps onto [lo, hi], so a draw
        // can sit on lo and classify as the previous facies.
        for (y, bound) in at_data.iter_mut().zip(&bounds) {
            *y = open_interval(*y, *bound);
        }
        let field = latent_field(
            &local.locs,
            &at_data,
            grid,
            &local.variograms[model],
            &local.search,
            &local.anisotropy,
            boitata_core::rng::realization_seed(params.seed, 2 * k as u64 + 1),
        )?;
        for (v, y) in values.iter_mut().zip(field) {
            v.push(y);
        }
    }
    Ok(values)
}

/// Regions of `facies`, each padded to `fields` axes. An unknown facies is
/// unconstrained.
fn facies_boxes(rule: &TruncationRule, facies: usize, fields: usize) -> Vec<Vec<(f64, f64)>> {
    let regions: Vec<Vec<(f64, f64)>> = rule
        .regions
        .iter()
        .filter(|r| r.facies == facies)
        .map(|r| (0..fields).map(|k| r.bound(k)).collect())
        .collect();
    if regions.is_empty() {
        vec![vec![ANY; fields]]
    } else {
        regions
    }
}

/// Intervals of `field` in the union of `regions`. With `y`, only the pieces
/// whose other axes contain the current value at `site`. Overlap is one piece:
/// the truncated density is that of the union, not the sum of the overlaps.
fn union_slices(
    regions: &[Vec<(f64, f64)>],
    field: usize,
    y: Option<&[Vec<f64>]>,
    site: usize,
) -> Vec<(f64, f64)> {
    let mut raw = Vec::new();
    for region in regions {
        let fits = y.is_none_or(|y| {
            region
                .iter()
                .enumerate()
                .all(|(j, &(lo, hi))| j == field || (y[j][site] > lo && y[j][site] <= hi))
        });
        if fits && region[field].1 > region[field].0 {
            raw.push(region[field]);
        }
    }
    if raw.len() < 2 {
        return raw;
    }
    raw.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let mut w = 0;
    for r in 1..raw.len() {
        if raw[r].0 <= raw[w].1 {
            raw[w].1 = raw[w].1.max(raw[r].1);
        } else {
            w += 1;
            raw[w] = raw[r];
        }
    }
    raw.truncate(w + 1);
    raw
}

/// Gibbs sample of each field, truncated to the union `boxes[datum]`.
fn gibbs_in_regions(
    systems: &[GibbsSystem],
    which: &[usize],
    boxes: &[Vec<Vec<(f64, f64)>>],
    params: &GibbsParams,
) -> Vec<Vec<f64>> {
    let n = boxes.len();
    let n_fields = which.len();
    let mut rng = StdRng::seed_from_u64(params.seed);
    let mut y = vec![vec![0.0; n]; n_fields];
    for i in 0..n {
        for k in 0..n_fields {
            let allowed = union_slices(&boxes[i], k, None, i);
            y[k][i] = draw_on_intervals(&mut rng, 0.0, 1.0, &allowed);
        }
    }
    let sweeps = params.burn_in + params.iterations.max(1);
    for _ in 0..sweeps {
        for k in 0..n_fields {
            for i in 0..n {
                let mut allowed = union_slices(&boxes[i], k, Some(&y), i);
                if allowed.is_empty() {
                    allowed = union_slices(&boxes[i], k, None, i);
                }
                let Some((mean, sd)) = systems[which[k]].conditional(&y[k], i) else {
                    continue;
                };
                y[k][i] = draw_on_intervals(&mut rng, mean, sd, &allowed);
            }
        }
    }
    y
}

fn open_interval(y: f64, (lo, hi): (f64, f64)) -> f64 {
    if y > lo && y <= hi {
        return y;
    }
    if lo.is_finite() {
        let up = lo.next_up();
        if up <= hi {
            return up;
        }
    }
    if hi.is_finite() && hi > lo {
        return hi;
    }
    if y.is_finite() { y } else { 0.0 }
}

/// An infinite turning-bands radius would visit every node. The practical
/// range is the farthest lag that still has covariance.
fn neighborhood(base: &Search, vg: &Variogram) -> Search {
    if base.radius.is_finite() {
        return base.clone();
    }
    let range = vg.structures.iter().map(|s| s.range).fold(0.0, f64::max);
    Search {
        radius: range.max(f64::MIN_POSITIVE),
        ..base.clone()
    }
}

struct Latent<'a> {
    vg: &'a Variogram,
}

impl Space for Latent<'_> {
    fn neighbor(&self, value: f64, _trend: f64, _domain: Option<u32>) -> f64 {
        value
    }

    fn variogram(&self, _: Option<u32>) -> &Variogram {
        self.vg
    }

    fn mean(&self, _: Option<u32>) -> f64 {
        0.0
    }

    fn draw(
        &self,
        mean: f64,
        variance: f64,
        _node: usize,
        _domain: Option<u32>,
        _trend: f64,
        z: f64,
    ) -> (f64, f64) {
        let y = mean + variance.sqrt() * z;
        (y, y)
    }

    fn marginal(&self, _node: usize, _domain: Option<u32>, _trend: f64, z: f64) -> (f64, f64) {
        (z, z)
    }
}

fn latent_field(
    locs: &[(f64, f64, f64)],
    values: &[f64],
    grid: &[(f64, f64, f64)],
    vg: &Variogram,
    search: &Search,
    local: &LocalAnisotropy,
    seed: u64,
) -> Result<Vec<f64>> {
    let vg = sgs::unit_sill(vg);
    let params = SgsParams {
        search: vec![neighborhood(search, &vg)],
        seed,
    };
    let space = Latent { vg: &vg };
    sgs::sequential(
        &space,
        values.to_vec(),
        locs,
        values,
        vec![None; locs.len()],
        None,
        None,
        grid,
        &vg,
        &params,
        Some(local),
        None,
        |_, _, _, _| {},
    )
    .map(|r| r.values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use estimation::lva::LocalAnisotropy;
    use variogram::model::Model;
    use variogram::{Angles, Anisotropy};

    fn split(field: usize, children: Vec<Hierarchy>) -> Hierarchy {
        Hierarchy::Split { field, children }
    }

    fn leaf(f: usize) -> Hierarchy {
        Hierarchy::Facies(f)
    }

    #[test]
    fn proportions_rule_partitions_and_thresholds() {
        let rule = TruncationRule::from_proportions(&[0.5, 0.5]);
        assert_eq!(rule.classify(&[-1.0]), 0);
        assert_eq!(rule.classify(&[1.0]), 1);
        let i0 = rule.facies_intervals(0, 2);
        assert!(i0[0].0.is_infinite() && i0[0].1.abs() < 1e-9, "{i0:?}");
        assert_eq!(i0[1], ANY);
    }

    #[test]
    fn hierarchy_boxes_carry_the_proportions() {
        // Y₁ splits facies 0 from the rest; Y₂ orders 1 and 2; Y₃ splits 2 from 3.
        let tree = split(
            0,
            vec![
                leaf(0),
                split(1, vec![leaf(1), split(2, vec![leaf(2), leaf(3)])]),
            ],
        );
        let p = [0.4, 0.3, 0.2, 0.1];
        tree.validate(4, 3).unwrap();
        let rule = tree.rule(&p);
        for r in &rule.regions {
            let mass: f64 = r
                .bounds
                .iter()
                .map(|&(lo, hi)| transforms::normal::phi(hi) - transforms::normal::phi(lo))
                .product();
            assert!((mass - p[r.facies]).abs() < 1e-8, "{r:?} mass {mass}");
        }
        assert!(tree.validate(4, 2).is_err());
        assert!(split(0, vec![leaf(0), leaf(0)]).validate(1, 1).is_err());
        assert!(split(0, vec![leaf(0)]).validate(2, 1).is_err());
    }

    fn plane(n: usize) -> Vec<(f64, f64, f64)> {
        (0..n * n)
            .map(|i| ((i % n) as f64, (i / n) as f64, 0.0))
            .collect()
    }

    fn quiet_params(seed: u64) -> PgsParams {
        PgsParams {
            bands: TurningBandsParams {
                n_bands: 400,
                seed,
                ..Default::default()
            },
            gibbs: GibbsParams {
                seed,
                ..Default::default()
            },
            seed,
        }
    }

    #[test]
    fn three_field_hierarchy_reproduces_proportions_and_forbids_contacts() {
        // Facies 0 | 1 | {2, 3} along Y₁: 0 never touches 2 or 3.
        let tree = split(
            0,
            vec![
                leaf(0),
                leaf(1),
                split(1, vec![leaf(2), split(2, vec![leaf(3), leaf(4)])]),
            ],
        );
        let p = [0.3, 0.25, 0.2, 0.15, 0.1];
        let rule = tree.rule(&p);
        let n = 80;
        let grid = plane(n);
        let data = vec![(40.0, 40.0, 0.0)];
        let vgs = vec![Variogram::single(Model::Gaussian, 1.0, 20.0); 3];
        let mut share = [0.0; 5];
        let reals = 16;
        for seed in 0..reals {
            let f = plurigaussian(&data, &[1], &grid, &vgs, &rule, &quiet_params(seed)).unwrap();
            for &c in &f {
                share[c] += 1.0 / (grid.len() * reals as usize) as f64;
            }
            for i in 0..grid.len() {
                for j in [i + 1, i + n] {
                    if j < grid.len() && (j != i + 1 || (i + 1) % n != 0) {
                        let pair = (f[i].min(f[j]), f[i].max(f[j]));
                        assert!(
                            !matches!(pair, (0, 2) | (0, 3) | (0, 4)),
                            "forbidden contact {pair:?} at seed {seed}"
                        );
                    }
                }
            }
        }
        for (s, q) in share.iter().zip(p) {
            assert!((s - q).abs() < 0.03, "shares {share:?} vs {p:?}");
        }
    }

    #[test]
    fn bivariate_normal_matches_closed_forms() {
        let pos = (0.0, f64::INFINITY);
        for rho in [-0.9f64, -0.3, 0.0, 0.5, 0.95] {
            let orthant = 0.25 + rho.asin() / (2.0 * std::f64::consts::PI);
            assert!(
                (bivariate(pos, pos, rho) - orthant).abs() < 1e-9,
                "rho {rho}"
            );
        }
        let i = (-0.4, 1.1);
        let p = phi(1.1) - phi(-0.4);
        assert!((bivariate(i, i, 0.0) - p * p).abs() < 1e-12);
        assert!(
            (bivariate(i, i, 1.0) - p).abs() < 1e-6,
            "{} vs {p}",
            bivariate(i, i, 1.0)
        );
    }

    #[test]
    fn fitted_latent_ranges_reproduce_indicator_variograms() {
        let tree = split(0, vec![leaf(0), split(1, vec![leaf(1), leaf(2)])]);
        let rule = tree.rule(&[0.3, 0.45, 0.25]);
        let truth = [
            Variogram::single(Model::Spherical, 1.0, 40.0),
            Variogram::single(Model::Exponential, 1.0, 15.0),
        ];
        let lags: Vec<f64> = (1..=20).map(|i| i as f64 * 3.0).collect();
        let exps: Vec<variogram::Experimental> = (0..3)
            .map(|f| variogram::Experimental {
                gammas: lags
                    .iter()
                    .map(|&h| {
                        let rho: Vec<f64> = truth.iter().map(|v| v.cov(h)).collect();
                        rule.indicator_gammas(&rho, 3)[f]
                    })
                    .collect(),
                lags: lags.clone(),
                counts: vec![100; lags.len()],
                covariances: None,
            })
            .collect();
        // Facies 0's semivariogram reaches p(1 − p) at the sill.
        let sill = exps[0].gammas.last().unwrap();
        assert!((sill - 0.3 * 0.7).abs() < 1e-6, "sill {sill}");
        let start = [
            Variogram::single(Model::Spherical, 1.0, 10.0),
            Variogram::single(Model::Exponential, 1.0, 60.0),
        ];
        let refs: Vec<Option<&variogram::Experimental>> = exps.iter().map(Some).collect();
        let fitted = fit_latent(&rule, &start, &refs).unwrap();
        for (f, t) in fitted.iter().zip(&truth) {
            let (a, b) = (f.structures[0].range, t.structures[0].range);
            assert!((a / b - 1.0).abs() < 0.01, "range {a} vs {b}");
        }
        assert!(fit_latent(&rule, &start, &[None, None, None]).is_err());
    }

    #[test]
    fn walking_the_tree_matches_its_boxes() {
        let tree = split(0, vec![leaf(2), split(1, vec![leaf(0), leaf(3)]), leaf(1)]);
        let p = [0.1, 0.4, 0.2, 0.3];
        let rule = tree.rule(&p);
        for i in 0..400 {
            let y = [(i % 20) as f64 / 5.0 - 2.0, (i / 20) as f64 / 5.0 - 2.0];
            assert_eq!(tree.classify(&y, &p), rule.classify(&y), "at {y:?}");
        }
    }

    #[test]
    fn local_proportions_follow_their_trend() {
        // Facies 0 falls from 80 % in the west to 20 % in the east.
        let tree = split(0, vec![leaf(0), split(1, vec![leaf(1), leaf(2)])]);
        let n = 80;
        let grid = plane(n);
        let at = |x: f64| {
            let p0 = 0.8 - 0.6 * x / (n - 1) as f64;
            vec![p0, (1.0 - p0) / 2.0, (1.0 - p0) / 2.0]
        };
        let props: Vec<Vec<f64>> = grid.iter().map(|g| at(g.0)).collect();
        let data = vec![(40.0, 40.0, 0.0)];
        let vgs = vec![Variogram::single(Model::Spherical, 1.0, 15.0); 2];
        let (mut west, mut east) = (0.0, 0.0);
        let reals = 10;
        for seed in 0..reals {
            let f = plurigaussian_local(
                &data,
                &[1],
                &grid,
                &vgs,
                &tree,
                &[at(40.0)],
                &props,
                &quiet_params(seed),
            )
            .unwrap();
            for (g, &c) in grid.iter().zip(&f) {
                let share = (c == 0) as u8 as f64 / (reals as f64 * (n * n / 4) as f64);
                if g.0 < 20.0 {
                    west += share;
                } else if g.0 >= 60.0 {
                    east += share;
                }
            }
        }
        let expect = |x0: usize| (x0..x0 + 20).map(|x| at(x as f64)[0]).sum::<f64>() / 20.0;
        assert!(
            (west - expect(0)).abs() < 0.05,
            "west {west} vs {}",
            expect(0)
        );
        assert!(
            (east - expect(60)).abs() < 0.05,
            "east {east} vs {}",
            expect(60)
        );
        assert!(
            plurigaussian_local(
                &data,
                &[1],
                &grid,
                &vgs,
                &tree,
                &[],
                &props,
                &quiet_params(0)
            )
            .is_err()
        );
    }

    #[test]
    fn a_prepared_model_matches_a_fresh_call_at_every_seed() {
        let data_locs: Vec<_> = (0..12).map(|i| (i as f64 * 3.0, 1.0, 0.0)).collect();
        let facies: Vec<_> = (0..12).map(|i| i % 2).collect();
        let grid: Vec<_> = (0..40)
            .map(|i| ((i % 8) as f64, (i / 8) as f64, 0.0))
            .collect();
        let vgs = vec![
            Variogram::single(Model::Spherical, 1.0, 8.0),
            Variogram::single(Model::Spherical, 1.0, 8.0),
        ];
        let rule = TruncationRule::from_proportions(&[0.6, 0.4]);
        let bands = TurningBandsParams {
            n_bands: 40,
            ..Default::default()
        };
        let prepared = LatentFields::new(&data_locs, &grid, &vgs, &bands).unwrap();
        let mut draws = vec![];
        for seed in [1, 4] {
            let params = PgsParams {
                bands: bands.clone(),
                gibbs: GibbsParams {
                    iterations: 5,
                    burn_in: 1,
                    seed,
                },
                seed,
            };
            let fresh = plurigaussian(&data_locs, &facies, &grid, &vgs, &rule, &params).unwrap();
            let reused = prepared.categories(&facies, &grid, &rule, &params).unwrap();
            assert_eq!(fresh, reused);
            draws.push(fresh);
        }
        assert_ne!(draws[0], draws[1]);
    }

    #[test]
    fn realizations_depend_on_the_seed_not_the_thread_count() {
        let rule = split(0, vec![leaf(0), split(1, vec![leaf(1), leaf(2)])]).rule(&[0.4, 0.3, 0.3]);
        let grid = plane(30);
        let data = vec![(3.0, 4.0, 0.0), (20.0, 25.0, 0.0), (12.0, 8.0, 0.0)];
        let vgs = vec![Variogram::single(Model::Spherical, 1.0, 10.0); 2];
        let run = |threads: usize, seed: u64| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    plurigaussian(&data, &[0, 1, 2], &grid, &vgs, &rule, &quiet_params(seed))
                        .unwrap()
                })
        };
        assert_eq!(run(1, 5), run(4, 5));
        assert_ne!(run(4, 5), run(4, 6));
    }

    #[test]
    fn conditional_facies_honor_data() {
        let data_locs = vec![
            (0.0, 0.0, 0.0),
            (100.0, 0.0, 0.0),
            (0.0, 100.0, 0.0),
            (100.0, 100.0, 0.0),
        ];
        let data_facies = vec![0usize, 1, 2, 0];
        let mut grid = data_locs.clone();
        grid.push((50.0, 50.0, 0.0));
        let vg = Variogram::single(Model::Spherical, 1.0, 250.0);
        let rule = split(0, vec![leaf(0), split(1, vec![leaf(1), leaf(2)])]).rule(&[0.4, 0.3, 0.3]);
        let params = PgsParams {
            bands: TurningBandsParams {
                n_bands: 200,
                step: Some(5.0),
                seed: 3,
                ..Default::default()
            },
            gibbs: GibbsParams {
                iterations: 200,
                burn_in: 50,
                seed: 3,
            },
            seed: 3,
        };
        let vgs = [vg.clone(), vg];
        let facies = plurigaussian(&data_locs, &data_facies, &grid, &vgs, &rule, &params).unwrap();
        assert_eq!(&facies[..4], &data_facies[..]);
        assert!(plurigaussian(&data_locs, &data_facies, &grid, &vgs[..1], &rule, &params).is_err());
    }

    #[test]
    fn explicit_regions_classify() {
        let rule = TruncationRule {
            regions: vec![
                Region {
                    bounds: vec![(f64::NEG_INFINITY, 0.0)],
                    facies: 0,
                },
                Region {
                    bounds: vec![(0.0, f64::INFINITY), (f64::NEG_INFINITY, 0.0)],
                    facies: 1,
                },
                Region {
                    bounds: vec![(0.0, f64::INFINITY), (0.0, f64::INFINITY)],
                    facies: 2,
                },
            ],
        };
        assert_eq!(rule.fields(), 2);
        assert_eq!(rule.classify(&[-1.0, 5.0]), 0);
        assert_eq!(rule.classify(&[1.0, -1.0]), 1);
        assert_eq!(rule.classify(&[1.0, 1.0]), 2);
    }

    #[test]
    fn a_facies_of_two_tails_is_not_filled_by_the_gap() {
        // Facies 0 is Y ≤ -1 or Y > 1. The bounding box is the whole line and
        // would draw the middle facies.
        let rule = TruncationRule {
            regions: vec![
                Region {
                    bounds: vec![(f64::NEG_INFINITY, -1.0)],
                    facies: 0,
                },
                Region {
                    bounds: vec![(-1.0, 1.0)],
                    facies: 1,
                },
                Region {
                    bounds: vec![(1.0, f64::INFINITY)],
                    facies: 0,
                },
            ],
        };
        let loc = [(0.0, 0.0, 0.0)];
        let vg = Variogram::single(Model::Spherical, 1.0, 10.0);
        for seed in 0..8 {
            let params = PgsParams {
                bands: TurningBandsParams {
                    n_bands: 8,
                    seed,
                    ..Default::default()
                },
                gibbs: GibbsParams {
                    iterations: 20,
                    burn_in: 5,
                    seed,
                },
                seed,
            };
            let facies =
                plurigaussian(&loc, &[0], &loc, std::slice::from_ref(&vg), &rule, &params).unwrap();
            assert_eq!(facies, vec![0], "seed {seed}");
        }
    }

    fn stretched() -> (Variogram, impl Fn(&[(f64, f64, f64)]) -> LocalAnisotropy) {
        let aniso = Anisotropy::new(Angles {
            azimuth: 35.0,
            dip: 0.0,
            rake: 0.0,
            major: 1.0,
            semi: 0.45,
            minor: 0.25,
        })
        .unwrap();
        let vg = Variogram::single(Model::Spherical, 1.0, 6.0).with_anisotropy(aniso);
        let field = |grid: &[(f64, f64, f64)]| {
            LocalAnisotropy::new(
                grid.to_vec(),
                vec![[35.0, 0.0, 0.0]; grid.len()],
                vec![[0.45, 0.25]; grid.len()],
            )
            .unwrap()
        };
        (vg, field)
    }

    fn lva_params(seed: u64) -> PgsParams {
        PgsParams {
            bands: TurningBandsParams {
                n_bands: 40,
                seed,
                ..Default::default()
            },
            gibbs: GibbsParams {
                iterations: 20,
                burn_in: 5,
                seed,
            },
            seed,
        }
    }

    #[test]
    fn constant_local_anisotropy_reproduces_proportions_and_honors_data() {
        let (vg, field) = stretched();
        let n = 24;
        let grid = plane(n);
        let local = field(&grid);
        let tree = split(0, vec![leaf(0), split(1, vec![leaf(1), leaf(2)])]);
        let p = [0.5, 0.3, 0.2];
        let rule = tree.rule(&p);
        let vgs = vec![vg; 2];
        let data = vec![grid[n * 12 + 12]];
        let bands = &TurningBandsParams::default();
        let prepared = LatentFields::with_anisotropy(&data, &grid, &vgs, bands, &local).unwrap();
        let plain = plurigaussian(&data, &[1], &grid, &vgs, &rule, &lva_params(2)).unwrap();
        let once = prepared
            .categories(&[1], &grid, &rule, &lva_params(2))
            .unwrap();
        assert_ne!(plain, once);
        assert_eq!(once[n * 12 + 12], 1);
        let mut share = [0.0; 3];
        let reals = 12;
        for seed in 0..reals {
            let f = prepared
                .categories(&[1], &grid, &rule, &lva_params(seed))
                .unwrap();
            assert_eq!(f[n * 12 + 12], 1, "seed {seed}");
            for &c in &f {
                share[c] += 1.0 / (grid.len() * reals as usize) as f64;
            }
        }
        for (s, q) in share.iter().zip(p) {
            assert!((s - q).abs() < 0.06, "shares {share:?} vs {p:?}");
        }
        let short =
            LocalAnisotropy::new(vec![grid[0]], vec![[0.0, 0.0, 0.0]], vec![[1.0, 1.0]]).unwrap();
        let Err(err) = LatentFields::with_anisotropy(&data, &grid, &vgs, bands, &short) else {
            panic!("expected a length error");
        };
        assert!(
            err.to_string()
                .contains("one local anisotropy per grid node"),
            "{err}"
        );
    }

    #[test]
    fn local_anisotropy_honors_every_datum() {
        let (vg, field) = stretched();
        let n = 12;
        let grid = plane(n);
        let local = field(&grid);
        let corners = [0, n - 1, n * (n - 1), n * n - 1];
        let data: Vec<_> = corners.map(|i| grid[i]).into();
        let facies = [0usize, 1, 2, 0];
        let rule = split(0, vec![leaf(0), split(1, vec![leaf(1), leaf(2)])]).rule(&[0.4, 0.3, 0.3]);
        let vgs = [vg.clone(), vg];
        let prepared = LatentFields::with_anisotropy(
            &data,
            &grid,
            &vgs,
            &TurningBandsParams::default(),
            &local,
        )
        .unwrap();
        for seed in 0..4 {
            let f = prepared
                .categories(&facies, &grid, &rule, &lva_params(seed))
                .unwrap();
            for (&i, c) in corners.iter().zip(facies) {
                assert_eq!(f[i], c, "seed {seed} node {i}");
            }
        }
    }

    #[test]
    fn local_anisotropy_follows_local_proportions() {
        let (vg, field) = stretched();
        let n = 20;
        let grid = plane(n);
        let local = field(&grid);
        let tree = split(0, vec![leaf(0), split(1, vec![leaf(1), leaf(2)])]);
        let at = |x: f64| {
            let p0 = 0.8 - 0.6 * x / (n - 1) as f64;
            vec![p0, (1.0 - p0) / 2.0, (1.0 - p0) / 2.0]
        };
        let props: Vec<Vec<f64>> = grid.iter().map(|g| at(g.0)).collect();
        let data = vec![(10.0, 10.0, 0.0)];
        let vgs = vec![vg; 2];
        let prepared = LatentFields::with_anisotropy(
            &data,
            &grid,
            &vgs,
            &TurningBandsParams::default(),
            &local,
        )
        .unwrap();
        let (mut west, mut east) = (0.0, 0.0);
        let reals = 8;
        for seed in 0..reals {
            let f = prepared
                .categories_local(&[1], &grid, &tree, &[at(10.0)], &props, &lva_params(seed))
                .unwrap();
            for (g, &c) in grid.iter().zip(&f) {
                let share = (c == 0) as u8 as f64 / (reals as f64 * (n * n / 4) as f64);
                if g.0 < 5.0 {
                    west += share;
                } else if g.0 >= 15.0 {
                    east += share;
                }
            }
        }
        let expect = |x0: usize| (x0..x0 + 5).map(|x| at(x as f64)[0]).sum::<f64>() / 5.0;
        assert!(
            (west - expect(0)).abs() < 0.08,
            "west {west} vs {}",
            expect(0)
        );
        assert!(
            (east - expect(15)).abs() < 0.08,
            "east {east} vs {}",
            expect(15)
        );
    }

    #[test]
    fn local_anisotropy_depends_on_the_seed_not_the_thread_count() {
        let vg = Variogram::single(Model::Spherical, 1.0, 5.0);
        let n = 16;
        let grid = plane(n);
        let angles: Vec<[f64; 3]> = grid
            .iter()
            .map(|g| [g.0 / n as f64 * 120.0, 0.0, 0.0])
            .collect();
        let local =
            LocalAnisotropy::new(grid.clone(), angles, vec![[0.4, 1.0]; grid.len()]).unwrap();
        let rule =
            split(0, vec![leaf(0), split(1, vec![leaf(1), leaf(2)])]).rule(&[0.4, 0.35, 0.25]);
        let data = vec![grid[0], grid[n * 8 + 4], grid[n * n - 1]];
        let vgs = vec![vg; 2];
        let prepared = LatentFields::with_anisotropy(
            &data,
            &grid,
            &vgs,
            &TurningBandsParams::default(),
            &local,
        )
        .unwrap();
        let run = |threads: usize, seed: u64| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    prepared
                        .categories(&[0, 1, 2], &grid, &rule, &lva_params(seed))
                        .unwrap()
                })
        };
        assert_eq!(run(1, 5), run(4, 5));
        assert_ne!(run(4, 5), run(4, 6));
    }
}
