use std::sync::Arc;

use arrow_array::{ArrayRef, Float64Array, RecordBatch, StringArray};
use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;
use serde::{Deserialize, Serialize};
use simulation::{
    BlockSupport, CategoricalSummary as CoreCategorical, ContinuousOptions, ContinuousSummary,
    GibbsParams, Hierarchy, ObjectSet, Param, PgsParams, Region, SgsParams, Shape, SisParams,
    TruncationRule, TurningBandsParams,
};
use variogram::Variogram as CoreVariogram;

use crate::args::{
    self, Point, array1, distinct, finite, floats, optional_finite, pick, points, rows, same_length,
};
use crate::categorical::by_target;
use crate::containers::PyBlockModel;
use crate::estimation::{Label, Search, codes, fit_codes, labels, plain_searches, targets};
use crate::invalid;
use crate::persist::{self, Columns, Found, Tabular};
use crate::table::Table;
use crate::variogram::Variogram;

fn err(e: simulation::SimError) -> PyErr {
    match e {
        simulation::SimError::Io(boitata_io::Error::Io(e)) => crate::error("FileError", e),
        e => invalid(e),
    }
}

fn not_fitted() -> PyErr {
    invalid("simulator is not fitted; call fit first")
}

/// `rows` as a `(rows, cols)` array, also when there are no rows.
fn matrix<'py, T: numpy::Element + Copy>(
    py: Python<'py>,
    rows: &[Vec<T>],
    cols: usize,
) -> Bound<'py, PyArray2<T>> {
    Array2::from_shape_vec((rows.len(), cols), rows.concat())
        .expect("rectangular rows")
        .into_pyarray(py)
}

/// Unit of the tonnes per row of a `simulate` grade–tonnage: that of
/// `tonnage`, or the volume of the blocks times that of `density`; None when
/// either is unknown.
fn tonnes_unit(
    targets: &Bound<PyAny>,
    blocks: Option<&PyBlockModel>,
    density: Option<&Bound<PyAny>>,
    tonnage: Option<&Bound<PyAny>>,
) -> PyResult<Option<String>> {
    if let Some(t) = tonnage {
        return crate::units::of(t, Some(targets));
    }
    let Some(d) = density else { return Ok(None) };
    let length = match blocks {
        Some(b) => b.0.length_unit.clone(),
        None if targets.cast::<PyBlockModel>().is_ok() => crate::units::length_of(targets)?,
        None => None,
    };
    Ok(length
        .zip(crate::units::of(d, Some(targets))?)
        .map(|(l, d)| format!("({l})^3*({d})")))
}

/// `keep=`: False, True or 0-based realization indices.
/// Grade–tonnage options of a continuous `simulate`, on `support`: the
/// blocks when simulating to them, else the targets. Tonnes per row from
/// `density` (a number, array or column) times the row's block volume, 1 per
/// point, or `tonnage` per row; one curve per text label of `categories`,
/// ascending, besides the curve over all rows.
fn tonnage_options(
    support: &Bound<PyAny>,
    rows: usize,
    cutoffs: Option<Vec<f64>>,
    density: Option<&Bound<PyAny>>,
    tonnage: Option<&Bound<PyAny>>,
    categories: Option<&Bound<PyAny>>,
) -> PyResult<Option<simulation::post::TonnageOptions>> {
    let Some(cutoffs) = cutoffs else {
        if density.is_some() || tonnage.is_some() || categories.is_some() {
            return Err(invalid(
                "density, tonnage and categories go with grade_tonnage_cutoffs",
            ));
        }
        return Ok(None);
    };
    let tonnes = match (density, tonnage) {
        (Some(d), None) => {
            let volumes = support
                .cast::<PyBlockModel>()
                .map_or_else(|_| vec![1.0; rows], |m| m.get().0.volumes());
            let d = crate::args::per_row(Some(support), d, rows, "density")?;
            volumes.iter().zip(d).map(|(v, d)| v * d).collect()
        }
        (None, Some(t)) => crate::args::per_row(Some(support), t, rows, "tonnage")?,
        _ => return Err(invalid("give one of density or tonnage")),
    };
    let (names, categories) = match categories {
        Some(c) => {
            let labels = crate::args::texts(
                &crate::args::column(Some(support), c, "categories")?,
                "categories",
            )?;
            crate::args::same_length(rows, labels.len(), "categories")?;
            let names: Vec<String> = labels
                .iter()
                .flatten()
                .cloned()
                .collect::<std::collections::BTreeSet<_>>()
                .into_iter()
                .collect();
            let codes = labels
                .iter()
                .map(|l| {
                    l.as_ref()
                        .map(|l| names.binary_search(l).expect("a name") as u32)
                })
                .collect();
            (names, Some(codes))
        }
        None => (vec![], None),
    };
    Ok(Some(simulation::post::TonnageOptions {
        cutoffs,
        tonnes,
        categories,
        names,
    }))
}

fn keep_arg(keep: Option<&Bound<PyAny>>) -> PyResult<simulation::Keep> {
    let Some(keep) = keep else {
        return Ok(simulation::Keep::None);
    };
    if let Ok(flag) = keep.cast::<pyo3::types::PyBool>() {
        return Ok(match flag.is_true() {
            true => simulation::Keep::All,
            false => simulation::Keep::None,
        });
    }
    if keep.is_instance_of::<pyo3::types::PyString>() {
        return Err(invalid("keep must be a bool or realization indices"));
    }
    keep.extract::<Vec<usize>>()
        .map(simulation::Keep::Indices)
        .map_err(|_| invalid("keep must be a bool or non-negative realization indices"))
}

fn int_rows(rows: &[Vec<usize>]) -> Vec<Vec<i64>> {
    rows.iter()
        .map(|r| r.iter().map(|&c| c as i64).collect())
        .collect()
}

/// Uncertainty at every target from `n` realizations of a continuous
/// variable. Per-cutoff and per-quantile arrays have one row per target and
/// one column per cutoff or quantile.
#[pyclass(module = "boitata", name = "SimulationSummary", frozen)]
pub struct SimulationSummary(
    ContinuousSummary,
    Option<Vec<args::Label>>,
    Option<String>,
    /// Unit of the tonnes per row of the grade–tonnage curves.
    Option<String>,
);

/// The length unit `variogram` and `searches` declare; they must agree.
fn parameters_unit(
    variogram: &Variogram,
    searches: &[crate::estimation::Search],
) -> PyResult<Option<String>> {
    let units = std::iter::once(variogram.1.length_unit.clone())
        .chain(searches.iter().map(|s| s.length_unit.clone()));
    crate::units::common_length(units)
}

impl From<ContinuousSummary> for SimulationSummary {
    fn from(summary: ContinuousSummary) -> Self {
        Self(summary, None, None, None)
    }
}

#[pymethods]
impl SimulationSummary {
    /// Writes arrays as Parquet columns and parameters as JSON in the file
    /// metadata; `from_parquet` reads it back.
    fn to_parquet(&self, path: std::path::PathBuf) -> PyResult<()> {
        crate::persist::to_parquet(<Self as pyo3::PyClass>::NAME, self, &path)
    }

    /// Reads `to_parquet` output; raises InvalidInput on another class's file
    /// or a newer format.
    #[staticmethod]
    fn from_parquet(path: std::path::PathBuf) -> PyResult<Self> {
        crate::persist::from_parquet(<Self as pyo3::PyClass>::NAME, &path)
    }

    fn _state(&self) -> PyResult<(String, Option<crate::persist::Columns>)> {
        crate::persist::state(<Self as pyo3::PyClass>::NAME, self)
    }

    fn _meta(&self) -> PyResult<String> {
        crate::persist::meta(<Self as pyo3::PyClass>::NAME, self)
    }

    #[staticmethod]
    fn _from_state(meta: &str, columns: Option<crate::persist::Columns>) -> PyResult<Self> {
        crate::persist::from_state(<Self as pyo3::PyClass>::NAME, meta, columns)
    }

    #[getter]
    fn n(&self) -> usize {
        self.0.n
    }

    /// Label of each row from `groups=`, in row order; None without it.
    #[getter]
    fn groups<'py>(&self, py: Python<'py>) -> PyResult<Option<Vec<Bound<'py, PyAny>>>> {
        self.1
            .as_ref()
            .map(|g| {
                g.iter()
                    .map(|l| crate::estimation::py_label(py, l))
                    .collect()
            })
            .transpose()
    }

    /// Mean of the realizations (E-type estimate).
    #[getter]
    fn mean<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::units::tag(
            array1(py, self.0.mean.clone()).into_any(),
            self.2.as_deref(),
        )
    }

    /// Variance across realizations.
    #[getter]
    fn variance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::units::tag(
            array1(py, self.0.variance.clone()).into_any(),
            crate::units::squared(self.2.as_deref()).as_deref(),
        )
    }

    #[getter]
    fn std<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::units::tag(
            array1(py, self.0.variance.iter().map(|v| v.sqrt()).collect()).into_any(),
            self.2.as_deref(),
        )
    }

    /// Grade–tonnage curves across realizations, from a `simulate` run with
    /// `grade_tonnage_cutoffs`.
    ///
    /// Parameters
    /// ----------
    /// probabilities : sequence of float, default (0.1, 0.5, 0.9)
    ///
    /// Returns
    /// -------
    /// Table
    ///     ``category`` (``all`` for all targets), ``cutoff``,
    ///     ``probability``, and the quantiles of ``tonnage``, ``metal`` and
    ///     ``mean_grade`` above the cutoff across realizations, each taken
    ///     on its own: the P50 tonnage and the P50 grade may come from
    ///     different realizations. ``mean_grade`` skips realizations with
    ///     no tonnes above the cutoff.
    #[pyo3(signature = (*, probabilities=vec![0.1, 0.5, 0.9]))]
    fn grade_tonnage(&self, probabilities: Vec<f64>) -> PyResult<Table> {
        let t = self.0.grade_tonnage.as_ref().ok_or_else(|| {
            invalid("no grade-tonnage curves; simulate with grade_tonnage_cutoffs=")
        })?;
        let rows = t.quantiles(&probabilities).map_err(invalid)?;
        let floats = |f: fn(&simulation::post::TonnageQuantile) -> f64| -> ArrayRef {
            Arc::new(Float64Array::from(rows.iter().map(f).collect::<Vec<_>>()))
        };
        let groups: StringArray = rows
            .iter()
            .map(|r| {
                Some(r.group.map_or_else(
                    || "all".to_string(),
                    |g| {
                        t.names
                            .get(g as usize)
                            .cloned()
                            .unwrap_or_else(|| g.to_string())
                    },
                ))
            })
            .collect();
        let batch = RecordBatch::try_from_iter([
            ("category", Arc::new(groups) as ArrayRef),
            ("cutoff", floats(|r| r.cutoff)),
            ("probability", floats(|r| r.probability)),
            ("tonnage", floats(|r| r.tonnage)),
            ("metal", floats(|r| r.metal)),
            ("mean_grade", floats(|r| r.mean_grade)),
        ])
        .map_err(invalid)?;
        let batch = crate::units::grade_tonnage(
            batch,
            self.3.as_deref(),
            self.2.as_deref(),
            &["probability"],
        )?;
        Ok(Table(batch))
    }

    /// Coefficient of variation across realizations, `std / mean`; NaN
    /// where the mean is 0.
    #[getter]
    fn cv<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        array1(py, self.0.cv())
    }

    /// Relative error per target: half the central `confidence` interval
    /// over its center, ``(q_hi - q_lo) / (2 * center)``.
    ///
    /// Parameters
    /// ----------
    /// confidence : float, default 0.9
    ///     Probability within the interval; 0.9 reads the 0.05 and 0.95
    ///     quantiles, which `quantiles=` must have requested.
    /// center : {"mean", "median"}
    ///     The median needs the 0.5 quantile too.
    ///
    /// Returns
    /// -------
    /// ndarray
    ///     NaN where the center is 0.
    #[pyo3(signature = (*, confidence=0.9, center="mean"))]
    fn relative_error<'py>(
        &self,
        py: Python<'py>,
        confidence: f64,
        center: &str,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let center = match center {
            "mean" => simulation::post::Center::Mean,
            "median" => simulation::post::Center::Median,
            _ => return Err(invalid("center must be 'mean' or 'median'")),
        };
        Ok(array1(
            py,
            self.0.relative_error(confidence, center).map_err(invalid)?,
        ))
    }

    #[getter]
    fn tolerances(&self) -> Vec<f64> {
        self.0.tolerances.clone()
    }

    /// `(targets, tolerances)` fraction of realizations within ``r * |mean|``
    /// of the mean, ``P(|Z - mean| <= r |mean|)``, for each tolerance ``r``
    /// of `simulate(tolerances=)`. With ``r = 0.15``, a row whose precision
    /// reaches 0.9 meets the common ±15 % at 90 % confidence criterion for
    /// measured resources. NaN where the mean is 0 or NaN.
    #[getter]
    fn precision<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        by_target(py, &self.0.precision, self.0.mean.len())
    }

    /// Checks the summary against a known truth, such as a reference
    /// realization the data were sampled from.
    ///
    /// Parameters
    /// ----------
    /// truth : array_like or str
    ///     True value of each summary row, or the column of `data` holding it.
    /// data : PointSet or BlockModel, optional
    ///     Container whose column `truth` names.
    /// confidence : float, default 0.9
    ///     Confidence of the maximum expected error (MEE, after Koppe),
    ///     `relative_error` at this confidence; needs the matching
    ///     quantiles, 0.05 and 0.95 for 0.9.
    /// cutoff : float, optional
    ///     Classifies each row as ore where the probability at or above `cutoff`,
    ///     which `simulate(cutoffs=)` must have requested, is at least
    ///     `probability`.
    /// probability : float, default 0.5
    ///     Probability at or above `cutoff` from which a row is ore.
    ///
    /// Returns
    /// -------
    /// Table
    ///     ``truth``, ``mean``, ``error`` (``(mean - truth) / truth``,
    ///     positive where the mean overestimates, NaN where the truth is
    ///     0), ``covered`` (``|truth - mean| / |mean|`` within the MEE, false
    ///     where the truth or the MEE is NaN), and
    ///     with `cutoff`, ``type_1`` (classified ore while the truth is below
    ///     the cutoff) and ``type_2`` (classified waste while the truth is at
    ///     or above it). One row per summary row.
    ///
    /// Raises
    /// ------
    /// InvalidInput
    ///     If the quantiles or the cutoff were not requested, or `truth` has
    ///     the wrong length.
    #[pyo3(signature = (truth, *, data=None, confidence=0.9, cutoff=None, probability=0.5))]
    fn validate(
        &self,
        truth: &Bound<PyAny>,
        data: Option<&Bound<PyAny>>,
        confidence: f64,
        cutoff: Option<&Bound<PyAny>>,
        probability: f64,
    ) -> PyResult<Table> {
        let unit = self.2.as_deref();
        let cutoff = cutoff
            .map(|c| crate::units::value(c, unit, "cutoff"))
            .transpose()?;
        // Truth in another unit than the summary is compared in the summary's.
        let to_summary = match (crate::units::of(truth, data)?, unit) {
            (Some(t), Some(u)) => boitata_core::units::conversion(&t, u).map_err(invalid)?,
            _ => 1.0,
        };
        let truth: Vec<f64> = floats(&args::column(data, truth, "truth")?, "truth")?
            .into_iter()
            .map(|v| v * to_summary)
            .collect();
        let v = self
            .0
            .validate(&truth, confidence, cutoff.map(|c| (c, probability)))
            .map_err(invalid)?;
        let float = |v: Vec<f64>| -> ArrayRef { Arc::new(Float64Array::from(v)) };
        let flag = |v: Vec<bool>| -> ArrayRef { Arc::new(arrow_array::BooleanArray::from(v)) };
        let mut columns = vec![
            ("truth", float(v.truth)),
            ("mean", float(v.mean)),
            ("error", float(v.error)),
            ("covered", flag(v.covered)),
        ];
        if let (Some(t1), Some(t2)) = (v.type_1, v.type_2) {
            columns.push(("type_1", flag(t1)));
            columns.push(("type_2", flag(t2)));
        }
        let batch = RecordBatch::try_from_iter(columns).map_err(invalid)?;
        let units = [("truth", unit), ("mean", unit), ("error", Some("ratio"))];
        Ok(Table(crate::units::label(batch, &units)?))
    }

    #[getter]
    fn cutoffs(&self) -> Vec<f64> {
        self.0.cutoffs.clone()
    }

    /// `(targets, cutoffs)` fraction of realizations at or above each cutoff,
    /// the rule of `grade_tonnage`.
    #[getter]
    fn probability_above<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        by_target(py, &self.0.probability_above, self.0.mean.len())
    }

    /// `(targets, cutoffs)` mean of the values at or above each cutoff; NaN
    /// where no realization is.
    #[getter]
    fn mean_above<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::units::tag(
            by_target(py, &self.0.mean_above, self.0.mean.len()).into_any(),
            self.2.as_deref(),
        )
    }

    #[getter]
    fn quantiles(&self) -> Vec<f64> {
        self.0.quantiles.clone()
    }

    /// `(targets, quantiles)` values at each requested quantile.
    #[getter]
    fn quantile_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::units::tag(
            by_target(py, &self.0.quantile_values, self.0.mean.len()).into_any(),
            self.2.as_deref(),
        )
    }

    /// Mean of each realization over all targets, `(n,)`.
    #[getter]
    fn realization_mean<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::units::tag(
            array1(py, self.0.realization_mean.clone()).into_any(),
            self.2.as_deref(),
        )
    }

    /// `(n, cutoffs)` fraction of targets at or above each cutoff in each realization.
    #[getter]
    fn realization_above<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        by_target(py, &self.0.realization_above, self.0.n)
    }

    /// Indices of the realizations kept with `keep=`.
    #[getter]
    fn kept(&self) -> Vec<usize> {
        self.0.kept.clone()
    }

    /// `(len(kept), targets)` kept realizations; None when none were kept.
    #[getter]
    fn realizations<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        (!self.0.kept.is_empty())
            .then(|| {
                let kept = matrix(py, &self.0.realizations, self.0.mean.len()).into_any();
                crate::units::tag(kept, self.2.as_deref())
            })
            .transpose()
    }
}

/// Uncertainty at every target from `n` realizations of categories.
#[pyclass(module = "boitata", name = "CategoricalSummary", frozen)]
pub struct CategoricalSummary(CoreCategorical);

#[pymethods]
impl CategoricalSummary {
    /// Writes arrays as Parquet columns and parameters as JSON in the file
    /// metadata; `from_parquet` reads it back.
    fn to_parquet(&self, path: std::path::PathBuf) -> PyResult<()> {
        crate::persist::to_parquet(<Self as pyo3::PyClass>::NAME, self, &path)
    }

    /// Reads `to_parquet` output; raises InvalidInput on another class's file
    /// or a newer format.
    #[staticmethod]
    fn from_parquet(path: std::path::PathBuf) -> PyResult<Self> {
        crate::persist::from_parquet(<Self as pyo3::PyClass>::NAME, &path)
    }

    fn _state(&self) -> PyResult<(String, Option<crate::persist::Columns>)> {
        crate::persist::state(<Self as pyo3::PyClass>::NAME, self)
    }

    fn _meta(&self) -> PyResult<String> {
        crate::persist::meta(<Self as pyo3::PyClass>::NAME, self)
    }

    #[staticmethod]
    fn _from_state(meta: &str, columns: Option<crate::persist::Columns>) -> PyResult<Self> {
        crate::persist::from_state(<Self as pyo3::PyClass>::NAME, meta, columns)
    }

    #[getter]
    fn n(&self) -> usize {
        self.0.n
    }

    /// `(targets, categories)` fraction of realizations in each category.
    #[getter]
    fn probabilities<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        by_target(py, &self.0.probabilities, self.0.most_likely.len())
    }

    /// Most probable category per target; ties go to the lowest.
    #[getter]
    fn most_likely<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        PyArray1::from_vec(py, self.0.most_likely.iter().map(|&c| c as i64).collect())
    }

    /// Least probable category per target among those a realization took;
    /// ties go to the lowest. -1 where one category takes every realization.
    #[getter]
    fn least_likely<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        let codes = self
            .0
            .least_likely()
            .iter()
            .map(|c| c.map_or(-1, |c| c as i64))
            .collect();
        PyArray1::from_vec(py, codes)
    }

    /// Entropy of the probabilities scaled to [0, 1]: 0 where every
    /// realization agrees, 1 where all categories are equally likely.
    #[getter]
    fn entropy<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        array1(py, self.0.entropy.clone())
    }

    /// `(n, categories)` share of targets in each category per realization.
    #[getter]
    fn proportions<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        matrix(py, &self.0.proportions, self.0.probabilities.len())
    }

    /// Indices of the realizations kept with `keep=`.
    #[getter]
    fn kept(&self) -> Vec<usize> {
        self.0.kept.clone()
    }

    /// `(len(kept), targets)` kept realizations; None when none were kept.
    #[getter]
    fn realizations<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<i64>>> {
        (!self.0.kept.is_empty()).then(|| {
            matrix(
                py,
                &int_rows(&self.0.realizations),
                self.0.most_likely.len(),
            )
        })
    }
}

/// Averages realizations at `grid` to the rows of `blocks`, each node weighted
/// by its volume when `targets` is a block model.
fn support(
    targets: &Bound<PyAny>,
    grid: &[Point],
    blocks: Option<PyRef<PyBlockModel>>,
) -> PyResult<Option<BlockSupport>> {
    let Some(blocks) = blocks else {
        return Ok(None);
    };
    let volumes = targets
        .cast::<PyBlockModel>()
        .ok()
        .map(|m| m.get().0.volumes());
    BlockSupport::new(grid, volumes.as_deref(), &blocks.0)
        .map(Some)
        .map_err(err)
}

fn averaged(support: &Option<BlockSupport>, values: Vec<f64>) -> simulation::Result<Vec<f64>> {
    match support {
        Some(s) => s.mean(&values),
        None => Ok(values),
    }
}

/// What a continuous `simulate` summarizes: the targets or `blocks`, then
/// the box averages of `window` or the volumes of `groups`.
struct Rows {
    blocks: Option<BlockSupport>,
    window: Option<simulation::Window>,
    groups: Option<BlockSupport>,
    /// Label of each `groups` volume.
    labels: Option<Vec<args::Label>>,
}

impl Rows {
    /// Rows each realization of `count` targets is summarized at.
    fn len(&self, count: usize) -> usize {
        match (&self.groups, &self.blocks) {
            (Some(g), _) => g.len(),
            (_, Some(b)) => b.len(),
            _ => count,
        }
    }

    fn is_identity(&self) -> bool {
        self.blocks.is_none() && self.window.is_none() && self.groups.is_none()
    }

    fn of(&self, values: Vec<f64>) -> simulation::Result<Vec<f64>> {
        let values = averaged(&self.blocks, values)?;
        match (&self.window, &self.groups) {
            (Some(w), _) => w.mean(&values),
            (_, Some(g)) => g.mean(&values),
            _ => Ok(values),
        }
    }
}

/// The [`Rows`] of a continuous `simulate` over `count` targets at `grid`
/// (empty only for BlockModel targets without `blocks`), and its
/// grade–tonnage options; `window`, `groups` and the tonnage arguments
/// describe the blocks when given, else the targets.
#[allow(clippy::too_many_arguments)]
fn summary_rows(
    py: Python,
    targets: &Bound<PyAny>,
    grid: &[Point],
    count: usize,
    blocks: Option<PyRef<PyBlockModel>>,
    window: Option<Vec<f64>>,
    groups: Option<&Bound<PyAny>>,
    grade_tonnage_cutoffs: Option<Vec<f64>>,
    density: Option<&Bound<PyAny>>,
    tonnage: Option<&Bound<PyAny>>,
    categories: Option<&Bound<PyAny>>,
) -> PyResult<(Rows, Option<simulation::post::TonnageOptions>)> {
    if window.is_some() && groups.is_some() {
        return Err(invalid("give one of window or groups"));
    }
    let holder = match &blocks {
        Some(b) => b.into_pyobject(py)?.to_owned().into_any(),
        None => targets.clone(),
    };
    let rows = blocks.as_ref().map_or(count, |b| b.0.len());
    let mut gt = tonnage_options(
        &holder,
        rows,
        grade_tonnage_cutoffs,
        density,
        tonnage,
        categories,
    )?;
    let model = holder.cast::<PyBlockModel>().ok();
    let window = window
        .map(|w| {
            let (x, y, z) = args::triple(w, 0.0, "window")?;
            match &model {
                Some(m) => simulation::Window::model(&m.get().0, [x, y, z]),
                None => simulation::Window::points(grid, [x, y, z]),
            }
            .map_err(err)
        })
        .transpose()?;
    let (groups, labels) = match groups {
        Some(g) => {
            let (codes, labels) = group_codes(&holder, g, rows)?;
            let weights = match &gt {
                Some(t) => Some(t.tonnes.clone()),
                None => model.map(|m| m.get().0.volumes()),
            };
            let groups = BlockSupport::groups(codes, weights.as_deref()).map_err(err)?;
            (Some(groups), Some(labels))
        }
        None => (None, None),
    };
    if let (Some(g), Some(t)) = (&groups, &mut gt) {
        if t.categories.is_some() {
            return Err(invalid("categories do not go with groups"));
        }
        t.tonnes = g.total(&t.tonnes).map_err(err)?;
    }
    let rows = Rows {
        blocks: support(targets, grid, blocks)?,
        window,
        groups,
        labels,
    };
    Ok((rows, gt))
}

/// Code of each row's `groups` label, None for a null label, and the
/// distinct labels sorted, numbers before text.
fn group_codes(
    holder: &Bound<PyAny>,
    arg: &Bound<PyAny>,
    rows: usize,
) -> PyResult<(Vec<Option<usize>>, Vec<args::Label>)> {
    let column = args::column(Some(holder), arg, "groups")?;
    let column = match column.hasattr("to_pylist")? {
        true => column.call_method0("to_pylist")?,
        false => column,
    };
    if column.is_instance_of::<pyo3::types::PyString>() {
        return Err(invalid(
            "groups must be a sequence of labels or a column name",
        ));
    }
    let labels = column
        .try_iter()
        .map_err(|_| invalid("groups must be a sequence of labels or a column name"))?
        .map(|item| args::label(&item?))
        .collect::<PyResult<Vec<_>>>()?;
    same_length(rows, labels.len(), "groups")?;
    let key = |l: &args::Label| match l {
        args::Label::Number(n) => (0, n.as_f64().unwrap_or_default(), String::new()),
        args::Label::Bool(b) => (0, f64::from(u8::from(*b)), String::new()),
        args::Label::String(s) => (1, 0.0, s.clone()),
        other => (1, 0.0, other.to_string()),
    };
    let order = |a: &(i32, f64, String), b: &(i32, f64, String)| {
        a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.cmp(&b.2))
    };
    let mut distinct: Vec<_> = labels.iter().flatten().map(|l| (key(l), l)).collect();
    distinct.sort_by(|a, b| order(&a.0, &b.0));
    distinct.dedup_by(|a, b| a.0 == b.0);
    let codes = labels
        .iter()
        .map(|l| {
            l.as_ref().map(|l| {
                distinct
                    .binary_search_by(|d| order(&d.0, &key(l)))
                    .expect("a label")
            })
        })
        .collect();
    Ok((codes, distinct.into_iter().map(|d| d.1.clone()).collect()))
}

fn majority(
    support: &Option<BlockSupport>,
    categories: Vec<usize>,
    k: usize,
) -> simulation::Result<Vec<usize>> {
    match support {
        Some(s) => s.majority(&categories, k),
        None => Ok(categories),
    }
}

struct Data {
    locs: Vec<Point>,
    values: Vec<f64>,
    weights: Option<Vec<f64>>,
    holes: Option<Vec<u32>>,
    trend: Option<Vec<f64>>,
    domains: Option<Vec<u32>>,
    /// A secondary variable at the data, for collocated cosimulation.
    secondary: Option<Vec<f64>>,
}

impl Data {
    /// Fails where the data cannot be transformed within each domain and
    /// `classes` trend classes (or as residuals when `classes` is `None`).
    fn check(&self, classes: Option<usize>) -> PyResult<()> {
        let residuals: Vec<f64>;
        let values = match (&self.trend, classes) {
            (Some(t), None) => {
                residuals = self.values.iter().zip(t).map(|(&v, &t)| v - t).collect();
                &residuals[..]
            }
            _ => &self.values[..],
        };
        simulation::Transforms::fit(
            values,
            self.weights.as_deref(),
            self.domains.as_deref(),
            self.trend.as_deref().zip(classes),
        )
        .map(|_| ())
        .map_err(err)
    }
}

fn shown(variogram: &CoreVariogram, length_unit: &Option<String>) -> Variogram {
    let units = crate::variogram::Units {
        length_unit: length_unit.clone(),
        unit: None,
    };
    Variogram(variogram.clone(), units)
}

fn classes() -> usize {
    10
}

fn no_conditioning<C>() -> Vec<Option<C>> {
    Vec::new()
}

/// The trend at the `nodes` targets, given or read from the `targets` column
/// it names, when fitted with a trend.
fn trend_at(
    d: &Data,
    targets: &Bound<PyAny>,
    nodes: usize,
    trend: Option<&Bound<PyAny>>,
) -> PyResult<Option<Vec<f64>>> {
    let trend = match (&d.trend, trend) {
        (None, None) => return Ok(None),
        (Some(_), Some(t)) => t,
        (Some(_), None) => return Err(invalid("fitted with a trend; give trend at the targets")),
        (None, Some(_)) => return Err(invalid("trend at the targets needs trend at fit")),
    };
    let at_nodes = finite(&args::column(Some(targets), trend, "trend")?, "trend")?;
    same_length(nodes, at_nodes.len(), "trend")?;
    Ok(Some(at_nodes))
}

/// Coordinates keeping the first sample of each location shared within a
/// domain of `domains`, the kept rows and their hole codes; the others are
/// reported by `holes` in a warning.
fn located(
    coords: &Bound<PyAny>,
    n: usize,
    what: &str,
    holes: Option<&Bound<PyAny>>,
    domains: Option<&[u32]>,
) -> PyResult<(Vec<Point>, Vec<usize>, Option<Vec<u32>>)> {
    let locs = points(coords)?;
    same_length(locs.len(), n, what)?;
    let holes = args::holes(holes, locs.len())?;
    let names = holes.as_ref().map(|h| &h.0[..]);
    let keep = args::distinct_in(coords.py(), &locs, names, domains)?;
    let codes = holes.map(|h| pick(&h.1, &keep));
    Ok((pick(&locs, &keep), keep, codes))
}

/// `domains`, or the `domain_column` of `data`; not both.
fn domain_arg<'py>(
    data: &Bound<'py, PyAny>,
    domains: Option<&Bound<'py, PyAny>>,
    domain_column: Option<&str>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    match (domains, domain_column) {
        (Some(_), Some(_)) => Err(invalid("give one of domains or domain_column")),
        (None, Some(c)) => args::named(Some(data), c, "domain_column").map(Some),
        (d, None) => Ok(d.cloned()),
    }
}

/// `arg`, or the column of `coords` it names.
fn resolve<'py>(
    coords: &Bound<'py, PyAny>,
    arg: Option<&Bound<'py, PyAny>>,
    what: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    arg.map(|a| args::column(Some(coords), a, what)).transpose()
}

/// The column `name` of the block model file `path`, read `rows` blocks at a
/// time.
fn file_column<'py>(
    py: Python<'py>,
    path: &std::path::Path,
    name: &str,
    rows: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let io = |e| err(simulation::SimError::Io(e));
    let reader = boitata_io::BlockModelReader::open(path).map_err(io)?;
    if !reader.column_names().iter().any(|c| c == name) {
        return Err(crate::table::missing(name, reader.column_names().to_vec()));
    }
    let parts = reader
        .chunks(rows, Some(&[name]))
        .map_err(io)?
        .map(|chunk| Bound::new(py, PyBlockModel(chunk.map_err(io)?))?.get_item(name))
        .collect::<PyResult<Vec<_>>>()?;
    py.import("numpy")?.call_method1("concatenate", (parts,))
}

/// The data of `fit`, each argument an array or a column of `coords`, and the
/// labels of their domains, which every soft boundary of `search` must name.
#[allow(clippy::too_many_arguments)]
fn data(
    coords: &Bound<PyAny>,
    values: &Bound<PyAny>,
    weights: Option<&Bound<PyAny>>,
    holes: Option<&Bound<PyAny>>,
    trend: Option<&Bound<PyAny>>,
    domains: Option<&Bound<PyAny>>,
    domain_column: Option<&str>,
    secondary: Option<&Bound<PyAny>>,
    classes: Option<usize>,
    search: &[Search],
) -> PyResult<(Data, Option<Vec<Label>>)> {
    let values = finite(&args::column(Some(coords), values, "values")?, "values")?;
    let (fitted, codes) = match domain_arg(coords, domains, domain_column)? {
        None => (None, None),
        Some(obj) => {
            let (fitted, codes) = fit_codes(&obj, values.len())?;
            (Some(fitted), Some(codes))
        }
    };
    for s in search {
        s.resolve(fitted.as_deref())?;
    }
    let weights = optional_finite(resolve(coords, weights, "weights")?.as_ref(), "weights")?;
    if let Some(w) = &weights {
        same_length(values.len(), w.len(), "weights")?;
    }
    let holes = resolve(coords, holes, "holes")?;
    let holes = holes.as_ref();
    let trend = optional_finite(resolve(coords, trend, "trend")?.as_ref(), "trend")?;
    if let Some(t) = &trend {
        same_length(values.len(), t.len(), "trend")?;
    }
    let secondary = resolve(coords, secondary, "secondary")?;
    let secondary = optional_finite(secondary.as_ref(), "secondary")?;
    if let Some(s) = &secondary {
        same_length(values.len(), s.len(), "secondary")?;
    }
    let codes = codes.as_deref();
    let (locs, keep, holes) = located(coords, values.len(), "values", holes, codes)?;
    let data = Data {
        locs,
        values: pick(&values, &keep),
        weights: weights.map(|w| pick(&w, &keep)),
        holes,
        trend: trend.map(|t| pick(&t, &keep)),
        domains: codes.map(|d| pick(d, &keep)),
        secondary: secondary.map(|s| pick(&s, &keep)),
    };
    data.check(classes)?;
    Ok((data, fitted))
}

/// The searches with soft boundaries by the code of the `fitted` domains.
fn resolved(search: &[Search], fitted: Option<&[Label]>) -> PyResult<Vec<estimation::Search>> {
    search.iter().map(|s| s.resolve(fitted)).collect()
}

/// Domain codes of `n` nodes labeled by `obj` in the `fitted` domains, for
/// `method`.
fn node_domains(
    fitted: Option<&[Label]>,
    obj: Option<&Bound<PyAny>>,
    n: usize,
    method: &str,
) -> PyResult<Option<Vec<u32>>> {
    codes(fitted, obj, n, method)?
        .map(|codes| {
            codes
                .into_iter()
                .zip(labels(obj.expect("given with codes"), Some(n))?)
                .map(|(c, l)| c.ok_or_else(|| invalid(format!("domain {l} has no samples"))))
                .collect()
        })
        .transpose()
}

/// Domain codes of `nodes` nodes for each of `n` realizations, for `method`:
/// one row shared by all from labels as in [`node_domains`], or one row per
/// realization from an `(n, nodes)` array of simulated domains.
fn realization_domains(
    fitted: Option<&[Label]>,
    obj: Option<&Bound<PyAny>>,
    nodes: usize,
    n: usize,
    method: &str,
) -> PyResult<Option<Vec<Vec<u32>>>> {
    let np = obj.map(|o| o.py().import("numpy")).transpose()?;
    let simulated = match (obj, &np) {
        (Some(o), Some(np)) => np.call_method1("ndim", (o,))?.extract::<usize>()? == 2,
        _ => false,
    };
    if !simulated {
        return Ok(node_domains(fitted, obj, nodes, method)?.map(|c| vec![c]));
    }
    let array = np.expect("given").call_method1("asarray", (obj,))?;
    let rows = array.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    if rows.len() != n {
        return Err(invalid(format!(
            "domains: expected {n} realizations of domains, got {}",
            rows.len()
        )));
    }
    rows.iter()
        .map(|row| node_domains(fitted, Some(row), nodes, method))
        .collect()
}

/// Domain codes of realization `k`'s nodes among [`realization_domains`].
fn of_realization(rows: &Option<Vec<Vec<u32>>>, k: usize) -> Option<&[u32]> {
    rows.as_ref().map(|r| &r[k % r.len()][..])
}

/// The lattice of BlockModel targets, regular or masked.
fn lattice_of(targets: &Bound<PyAny>) -> Option<simulation::Lattice> {
    let model = targets.cast::<PyBlockModel>().ok()?;
    simulation::Lattice::from_model(&model.get().0)
}

/// [`lattice_of`], with a single layer at the elevation of 2D `data` (see
/// [`crate::estimation::plane`]).
fn leveled_lattice(
    targets: &Bound<PyAny>,
    data: impl IntoIterator<Item = Point>,
) -> Option<simulation::Lattice> {
    let lattice = lattice_of(targets)?;
    Some(match crate::estimation::plane(targets, data) {
        Some(z) => lattice.at_elevation(z),
        None => lattice,
    })
}

/// Validated GPU VRAM budget (`0` = auto from GPU device limits).
fn gpu_memory_budget(memory: Option<f64>) -> PyResult<u64> {
    if let Some(m) = memory {
        if !(m.is_finite() && m >= 1.0) {
            return Err(invalid(format!(
                "memory is {m}; give the bytes the run may take, a finite number of at least 1"
            )));
        }
        return Ok(m.min(u64::MAX as f64) as u64);
    }
    Ok(0)
}

/// Bytes a run may take: `memory` when given, else 70 % of the memory
/// available now.
fn memory_budget(py: Python, memory: Option<f64>) -> PyResult<u64> {
    if let Some(m) = memory {
        if !(m.is_finite() && m >= 1.0) {
            return Err(invalid(format!(
                "memory is {m}; give the bytes the run may take, a finite number of at least 1"
            )));
        }
        return Ok(m.min(u64::MAX as f64) as u64);
    }
    let free: u64 = py
        .import("boitata._memory")?
        .getattr("available")?
        .call0()?
        .extract()?;
    Ok(free / 10 * 7)
}

/// Bytes a sequential simulation takes per node while one realization is
/// simulated, beside its values, with `passes` search passes.
fn sequential_node_bytes(passes: usize) -> u64 {
    128 + 128 * passes.max(1) as u64
}

/// Sequential Gaussian simulation. `variogram` is the normal-score variogram
/// (rescaled to unit sill); data are normal-scored internally, with optional declustering
/// weights, and realizations are back-transformed.
///
/// With a trend at `fit`, the data are normal-scored within `classes`
/// equal-probability classes of the trend (a stepwise conditional transform
/// of ``[trend, values]``); `variogram` is then the variogram of those
/// scores, and each node is back-transformed within the class of its trend.
///
/// `search` is a Search, or a sequence of them as passes: each node takes
/// the first that finds `min_samples` among the data, as kriging by passes
/// does, or the last when none does, and is simulated from that pass's
/// neighbors among the data and the nodes already simulated.
///
/// With `domains` at `fit`, each domain is transformed on its own, with the
/// declustering weights and within its own trend classes, and its nodes are
/// back-transformed through its transform; `variogram` is the one
/// normal-score variogram of every domain. Search.soft lets data and nodes
/// already simulated of another domain inform a node within the soft
/// distance, each as its grade (and trend) transformed through the node's
/// domain; boundaries are hard without it. `high_grade` compares grades, of
/// data and of simulated nodes, with its threshold; a clamped neighbor is
/// kriged as the score of the threshold. One random path visits
/// the nodes of every domain. Simulated domains at `simulate`, one
/// realization of the domains per realization of the grades, carry the
/// uncertainty of the domains into the grades.
#[derive(Serialize, Deserialize)]
#[pyclass(module = "boitata", name = "SGS")]
pub struct Sgs {
    variogram: CoreVariogram,
    #[serde(deserialize_with = "one_or_more")]
    search: Vec<Search>,
    #[serde(default = "classes")]
    classes: usize,
    /// Labels of the fitted domains, indexed by code.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    domains: Option<Vec<Label>>,
    /// Correlation of primary and secondary scores, when fitted with a
    /// secondary variable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    correlation: Option<f64>,
    #[serde(skip)]
    data: Option<Data>,
    /// Unit of the fitted values, carried by the summaries.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    unit: Option<String>,
    /// Length unit of the variogram and search.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    length_unit: Option<String>,
    /// Length unit of the fitted coordinates.
    #[serde(skip)]
    coords_unit: Option<String>,
    coords_crs: Option<String>,
}

impl Sgs {
    /// The secondary variable at the targets and its transform, when fitted
    /// with one.
    fn secondary_at(
        &self,
        d: &Data,
        targets: &Bound<PyAny>,
        nodes: usize,
        n: usize,
        secondary: Option<&Bound<PyAny>>,
    ) -> PyResult<Option<(simulation::Secondary, Vec<Vec<f64>>)>> {
        let Some((at_data, rows)) = secondary_rows(d, targets, nodes, n, secondary)? else {
            return Ok(None);
        };
        let fitted =
            simulation::Secondary::fit(at_data, d.weights.as_deref(), &[], self.correlation)
                .map_err(err)?;
        Ok(Some((fitted, rows)))
    }
}

/// The secondary variable at the data and at the targets, one row shared by
/// every realization or one per realization, when fitted with one.
fn secondary_rows<'a>(
    d: &'a Data,
    targets: &Bound<PyAny>,
    nodes: usize,
    n: usize,
    secondary: Option<&Bound<PyAny>>,
) -> PyResult<Option<(&'a [f64], Vec<Vec<f64>>)>> {
    let (at_data, secondary) = match (&d.secondary, secondary) {
        (None, None) => return Ok(None),
        (Some(a), Some(s)) => (a, args::column(Some(targets), s, "secondary")?),
        (Some(_), None) => {
            return Err(invalid(
                "fitted with a secondary; give secondary at the targets",
            ));
        }
        (None, Some(_)) => {
            return Err(invalid("secondary at the targets needs secondary at fit"));
        }
    };
    let array = secondary
        .py()
        .import("numpy")?
        .call_method1("asarray", (&secondary, "float64"))?;
    let rows = match array.getattr("ndim")?.extract::<usize>()? {
        2 => args::rows(&array, "secondary")?,
        _ => vec![args::floats(&array, "secondary")?],
    };
    if rows.len() != 1 && rows.len() != n {
        return Err(invalid(format!(
            "secondary: expected {n} realizations, got {}",
            rows.len()
        )));
    }
    for row in &rows {
        same_length(nodes, row.len(), "secondary")?;
        if row.iter().any(|v| !v.is_finite()) {
            return Err(invalid("secondary must be finite at every target"));
        }
    }
    Ok(Some((at_data, rows)))
}

#[pymethods]
impl Sgs {
    /// Writes arrays as Parquet columns and parameters as JSON in the file
    /// metadata; `from_parquet` reads it back.
    fn to_parquet(&self, path: std::path::PathBuf) -> PyResult<()> {
        crate::persist::to_parquet(<Self as pyo3::PyClass>::NAME, self, &path)
    }

    /// Reads `to_parquet` output; raises InvalidInput on another class's file
    /// or a newer format.
    #[staticmethod]
    fn from_parquet(path: std::path::PathBuf) -> PyResult<Self> {
        crate::persist::from_parquet(<Self as pyo3::PyClass>::NAME, &path)
    }

    fn _state(&self) -> PyResult<(String, Option<crate::persist::Columns>)> {
        crate::persist::state(<Self as pyo3::PyClass>::NAME, self)
    }

    fn _meta(&self) -> PyResult<String> {
        crate::persist::meta(<Self as pyo3::PyClass>::NAME, self)
    }

    #[staticmethod]
    fn _from_state(meta: &str, columns: Option<crate::persist::Columns>) -> PyResult<Self> {
        crate::persist::from_state(<Self as pyo3::PyClass>::NAME, meta, columns)
    }

    #[new]
    #[pyo3(signature = (variogram, search, *, classes=10))]
    fn new(variogram: Variogram, search: &Bound<PyAny>, classes: usize) -> PyResult<Self> {
        let length_unit = parameters_unit(&variogram, &crate::estimation::searches(search)?)?;
        Ok(Self {
            length_unit,
            coords_unit: None,
            coords_crs: None,
            variogram: variogram.0,
            search: plain_searches(search, "SGS")?,
            classes,
            domains: None,
            correlation: None,
            data: None,
            unit: None,
        })
    }

    /// Correlation of the primary and secondary normal scores used in
    /// collocated cosimulation; None when fitted without `secondary`.
    #[getter]
    fn correlation(&self) -> Option<f64> {
        self.correlation
    }

    /// The variogram given at construction.
    #[getter]
    fn variogram(&self) -> Variogram {
        shown(&self.variogram, &self.length_unit)
    }

    /// The search passes given at construction.
    #[getter]
    fn search(&self) -> Vec<Search> {
        self.search.clone()
    }

    /// Number of fitted samples; None before `fit`.
    #[getter]
    fn n_samples(&self) -> Option<usize> {
        self.data.as_ref().map(|d| d.values.len())
    }

    /// The search pass of every target.
    ///
    /// A target takes the first search that finds `min_samples` among the
    /// data, whatever the realization; with the same searches, data, holes
    /// and variogram anisotropy this is the ``"pass"`` of kriging's
    /// ``predict(diagnostics=True)``.
    ///
    /// Parameters
    /// ----------
    /// targets : array_like or BlockModel
    /// anisotropy : LocalAnisotropy, optional
    ///     As in `simulate`.
    /// domains : array_like or label, optional
    ///     As in `simulate`.
    /// domain_column : str, optional
    ///     As in `simulate`.
    ///
    /// Returns
    /// -------
    /// ndarray
    ///     The pass, 1-based; NaN where no search finds enough data, and
    ///     `simulate` uses the last.
    #[pyo3(signature = (targets, *, anisotropy=None, domains=None, domain_column=None))]
    fn passes<'py>(
        &self,
        py: Python<'py>,
        targets: &Bound<PyAny>,
        anisotropy: Option<PyRef<crate::lva::LocalAnisotropy>>,
        domains: Option<&Bound<PyAny>>,
        domain_column: Option<&str>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let d = self.data.as_ref().ok_or_else(not_fitted)?;
        let grid = crate::estimation::leveled(targets, d.locs.iter().copied())?;
        let domains = domain_arg(targets, domains, domain_column)?;
        let nodes = node_domains(
            self.domains.as_deref(),
            domains.as_ref(),
            grid.len(),
            "passes",
        )?;
        let search = resolved(&self.search, self.domains.as_deref())?;
        let local = anisotropy.map(|a| a.at_targets(&grid));
        let passes = py
            .detach(|| {
                simulation::sgs_passes(
                    &d.locs,
                    &d.values,
                    d.holes.as_deref(),
                    zoned(d, &nodes),
                    &grid,
                    &self.variogram,
                    &search,
                    local.as_ref(),
                )
            })
            .map_err(err)?;
        let passes = passes
            .into_iter()
            .map(|p| p.map_or(f64::NAN, |p| (p + 1) as f64));
        Ok(array1(py, passes.collect()))
    }

    /// Takes the conditioning data. Samples sharing a location keep the
    /// first, with a warning naming their `holes`.
    ///
    /// Parameters
    /// ----------
    /// coords : array_like, shape (n, 2) or (n, 3), PointSet or BlockModel
    /// values : array_like, shape (n,), or str
    ///     Values, or the column of `coords` holding them; so for `weights`,
    ///     `holes` and `trend`.
    /// weights : array_like or str, optional
    ///     Declustering weights, for every normal score.
    /// holes : array_like or str, optional
    ///     Drill-hole ids or names, for `max_per_hole`.
    /// trend : array_like or str, optional
    ///     Trend at the data, from any model or estimator; `simulate` then
    ///     needs the trend at the targets.
    /// domains : array_like or label, optional
    ///     Domain label of each sample, or one label for all: strings,
    ///     numbers or booleans. Samples sharing a location in different
    ///     domains are all kept.
    /// domain_column : str, optional
    ///     The column of `coords` holding the domains, instead of `domains`.
    /// secondary : array_like or str, optional
    ///     A secondary variable at the data, for collocated cosimulation:
    ///     `simulate` then needs it at every target, and draws each node
    ///     from the collocated simple cokriging of its normal score from
    ///     its neighbors and the secondary score at the node, under the
    ///     Markov model (the cross-covariance is `correlation` times the
    ///     primary covariance). The secondary is normal-scored with the
    ///     declustering weights.
    /// correlation : float, optional
    ///     Correlation of the primary and secondary normal scores, in
    ///     [-1, 1]; by default the weighted correlation of their scores at
    ///     the data. 0 simulates as without `secondary`.
    ///
    /// Raises
    /// ------
    /// InvalidInput
    ///     If a Search.soft names a domain without samples, or has no
    ///     `domains` to work on, or both `domains` and `domain_column` are
    ///     given, or `correlation` comes without `secondary` or outside
    ///     [-1, 1].
    #[pyo3(signature = (coords, values, *, weights=None, holes=None, trend=None, domains=None, domain_column=None, secondary=None, correlation=None))]
    #[allow(clippy::too_many_arguments)]
    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        coords: &Bound<PyAny>,
        values: &Bound<PyAny>,
        weights: Option<&Bound<PyAny>>,
        holes: Option<&Bound<PyAny>>,
        trend: Option<&Bound<PyAny>>,
        domains: Option<&Bound<PyAny>>,
        domain_column: Option<&str>,
        secondary: Option<&Bound<PyAny>>,
        correlation: Option<f64>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        if correlation.is_some() && secondary.is_none() {
            return Err(invalid("correlation needs secondary"));
        }
        slf.unit = crate::units::of(values, Some(coords))?;
        slf.coords_unit = crate::units::length_of(coords)?;
        slf.coords_crs = crate::units::crs_of(coords)?;
        boitata_core::units::same_length_unit(
            (
                "the variogram and search lengths",
                slf.length_unit.as_deref(),
            ),
            ("samples", slf.coords_unit.as_deref()),
        )
        .map_err(invalid)?;
        let (d, fitted) = data(
            coords,
            values,
            weights,
            holes,
            trend,
            domains,
            domain_column,
            secondary,
            Some(slf.classes),
            &slf.search,
        )?;
        slf.correlation = match &d.secondary {
            None => None,
            Some(s) => {
                let scores = simulation::Transforms::fit(
                    &d.values,
                    d.weights.as_deref(),
                    d.domains.as_deref(),
                    d.trend.as_deref().map(|t| (t, slf.classes)),
                )
                .map_err(err)?
                .scores;
                let w = d.weights.as_deref();
                let fitted = simulation::Secondary::fit(s, w, &scores, correlation).map_err(err)?;
                Some(fitted.correlation)
            }
        };
        slf.data = Some(d);
        slf.domains = fitted;
        Ok(slf)
    }

    /// Summary of `n` realizations at `targets`, each seeded from `seed` and
    /// its index,
    /// with the probability and mean at or above each of `cutoffs` and the values at
    /// `quantiles`; the ``(n, targets)`` realizations only when `keep`.
    /// `anisotropy` (a LocalAnisotropy) orients each node's variogram and search.
    /// With `blocks` (a coarser BlockModel), each realization is averaged to
    /// its blocks, weighted by node volume, and summarized at block support;
    /// nodes outside every block are ignored and a block holding no node is
    /// an error. `window`, ``(dx, dy)`` or ``(dx, dy, dz)`` (dz 0 when
    /// left out), gives each row (the blocks when given, else the targets)
    /// the average of the rows whose center lies in the box of that size
    /// centered on it, along the model axes of a BlockModel or the world axes
    /// of points; boxes overlap, stop at the edge of the rows, weigh rows
    /// by volume and leave out NaN. Regular and masked models use
    /// summed-area tables, so the cost does not grow with the box. `groups`,
    /// a label per row or a column name, such as the period of a mine plan,
    /// summarizes the mean of each distinct label instead, weighted by
    /// volume, or by tonnes with `grade_tonnage_cutoffs` so that grade times
    /// tonnes is the metal, one row per label in ``numpy.unique`` order
    /// (numbers before text), named by `SimulationSummary.groups`; null labels belong to none, NaN
    /// values are left out, and `grade_tonnage_cutoffs` counts each volume
    /// with its rows' tonnes.
    /// Give one of `window` or `groups`. `trend`, needed when fitted with
    /// one, is the trend at the targets: an array, or the name of a column
    /// of PointSet or BlockModel targets; each node is back-transformed
    /// within its trend class before any averaging.
    /// `domains`, needed when fitted with them, labels the targets, or is one
    /// label for all; a target in a domain without samples raises
    /// InvalidInput. Simulated domains, an ``(n, targets)`` array such as
    /// the `realizations` of SIS or Plurigaussian, give each realization its
    /// own: realization ``k`` of the grades is simulated within row ``k``.
    /// `domain_column`, instead of `domains`, names the column of PointSet or
    /// BlockModel targets holding them. `secondary`, needed when fitted with
    /// one, is the secondary variable at the targets: an array, the name of
    /// a column of PointSet or BlockModel targets, or an ``(n, targets)``
    /// array such as the `realizations` of a simulation of the secondary,
    /// realization ``k`` then cosimulated with row ``k``.
    /// `path` orders the nodes. On a regular or masked BlockModel every
    /// realization follows, by default, one multigrid path (coarse cells
    /// first), so each node's neighbors and kriging weights are found once
    /// for a batch of realizations; a node on a datum takes its grade.
    /// "random" draws a new random path per realization, which points,
    /// sub-blocked models, simulated domains, octant searches, high-grade
    /// restrictions and soft boundaries need and the default then uses;
    /// "shared" raises InvalidInput where it cannot run. Local anisotropy
    /// uses the shared path on a regular or masked block model, the same
    /// choice as a run without it: a node's anisotropy does not change
    /// between realizations, so its neighbors and weights are found once.
    /// `batch`, on a shared path, is the number of realizations simulated
    /// together, by default as many as fit in `memory`; a run whose
    /// quantiles, tolerances and kept realizations alone exceed it raises
    /// InvalidInput. Realizations do not depend on `batch`. `memory`, the
    /// bytes the run may take (at least 1), defaults to 70 % of the memory
    /// available now; on a random path it bounds the realizations simulated
    /// at once, and a run whose single realization does not fit raises
    /// InvalidInput. Realizations do not depend on `memory`.
    /// `grade_tonnage_cutoffs` accumulates, per realization, the tonnes, metal
    /// and mean grade of the summary rows (the blocks when given) at or above
    /// each cutoff, as `grade_tonnage` counts them: tonnes from `density`, a
    /// number, array or column, times each row's block volume (1 per point),
    /// or `tonnage` per row; one curve per `categories` label besides all
    /// rows. `SimulationSummary.grade_tonnage` reads them. `tolerances`, such
    /// as ``(0.15,)``, gives `SimulationSummary.precision`, the fraction of
    /// realizations within ``r * |mean|`` of the mean for each tolerance
    /// ``r``; like `quantiles`, it holds every value.
    #[pyo3(signature = (targets, *, n=100, seed=0, cutoffs=None, quantiles=vec![], tolerances=vec![], keep=None, anisotropy=None, blocks=None, window=None, groups=None, trend=None, domains=None, domain_column=None, secondary=None, path=None, batch=None, grade_tonnage_cutoffs=None, density=None, tonnage=None, categories=None, memory=None, device=None))]
    #[allow(clippy::too_many_arguments)]
    fn simulate(
        &self,
        py: Python,
        targets: &Bound<PyAny>,
        n: usize,
        seed: u64,
        cutoffs: Option<&Bound<PyAny>>,
        quantiles: Vec<f64>,
        tolerances: Vec<f64>,
        keep: Option<&Bound<PyAny>>,
        anisotropy: Option<PyRef<crate::lva::LocalAnisotropy>>,
        blocks: Option<PyRef<PyBlockModel>>,
        window: Option<Vec<f64>>,
        groups: Option<&Bound<PyAny>>,
        trend: Option<&Bound<PyAny>>,
        domains: Option<&Bound<PyAny>>,
        domain_column: Option<&str>,
        secondary: Option<&Bound<PyAny>>,
        path: Option<&str>,
        batch: Option<usize>,
        grade_tonnage_cutoffs: Option<&Bound<PyAny>>,
        density: Option<&Bound<PyAny>>,
        tonnage: Option<&Bound<PyAny>>,
        categories: Option<&Bound<PyAny>>,
        memory: Option<f64>,
        device: Option<&str>,
    ) -> PyResult<SimulationSummary> {
        let dev = resolve_device(device)?;
        let grade = self.unit.as_deref();
        let cutoffs = cutoffs
            .map(|c| crate::units::values(c, grade, "cutoffs"))
            .transpose()?
            .unwrap_or_default();
        let grade_tonnage_cutoffs = grade_tonnage_cutoffs
            .map(|c| crate::units::values(c, grade, "grade_tonnage_cutoffs"))
            .transpose()?;
        let d = self.data.as_ref().ok_or_else(not_fitted)?;
        boitata_core::units::same_length_unit(
            ("samples", self.coords_unit.as_deref()),
            ("targets", crate::units::length_of(targets)?.as_deref()),
        )
        .map_err(invalid)?;
        crate::units::check_crs(self.coords_crs.as_deref(), targets, ("samples", "targets"))?;
        if !matches!(path, None | Some("shared" | "random")) {
            return Err(invalid(format!(
                "path must be 'shared' or 'random', got {:?}",
                path.unwrap_or_default()
            )));
        }
        let lattice = leveled_lattice(targets, d.locs.iter().copied());
        let mut grid = match &lattice {
            Some(_) => None,
            None => Some(crate::estimation::leveled(targets, d.locs.iter().copied())?),
        };
        let count = lattice
            .as_ref()
            .map_or_else(|| grid.as_ref().map_or(0, Vec::len), |l| l.len());
        let fitted = self.domains.as_deref();
        let domains = domain_arg(targets, domains, domain_column)?;
        let nodes = realization_domains(fitted, domains.as_ref(), count, n, "simulate")?;
        let secondary = self.secondary_at(d, targets, count, n, secondary)?;
        let search = resolved(&self.search, fitted)?;
        let at_nodes = trend_at(d, targets, count, trend)?;
        let unsupported = match &lattice {
            None => Some("targets that are not a regular or masked BlockModel"),
            Some(_) => simulation::shared_unsupported(
                &search,
                nodes.as_ref().is_some_and(|rows| rows.len() > 1),
            ),
        };
        let lattice = match (path, unsupported) {
            (Some("random"), _) | (None, Some(_)) => None,
            (_, None) => lattice,
            (_, Some(why)) => {
                return Err(invalid(format!(
                    "path='shared' does not support {why}; use path='random'"
                )));
            }
        };
        if grid.is_none() && (lattice.is_none() || blocks.is_some() || anisotropy.is_some()) {
            grid = Some(crate::estimation::leveled(targets, d.locs.iter().copied())?);
        }
        let grid = grid.unwrap_or_default();
        let trend = d
            .trend
            .as_deref()
            .zip(at_nodes.as_deref())
            .map(|(data, nodes)| simulation::Trend {
                data,
                nodes,
                classes: self.classes,
            });
        let tonnes = tonnes_unit(targets, blocks.as_deref(), density, tonnage)?;
        let (upscale, gt) = summary_rows(
            py,
            targets,
            &grid,
            count,
            blocks,
            window,
            groups,
            grade_tonnage_cutoffs,
            density,
            tonnage,
            categories,
        )?;
        let local = anisotropy.map(|a| a.at_targets(&grid));
        let options = ContinuousOptions {
            cutoffs,
            quantiles,
            keep: keep_arg(keep)?,
            tonnage: gt,
            tolerances,
        };
        let budget = memory_budget(py, memory)?;
        let varying_domains = nodes.as_ref().is_some_and(|rows| rows.len() > 1);
        let gpu_why = match &lattice {
            None => Some(
                "random-path simulation (requires regular or masked BlockModel with shared path)",
            ),
            Some(_) => simulation::gpu::sgs_gpu_unsupported(
                &search,
                &options,
                trend.is_some(),
                varying_domains,
                !upscale.is_identity(),
            ),
        };
        let use_gpu = match dev {
            simulation::Device::Cpu => false,
            simulation::Device::Gpu => {
                if let Some(why) = gpu_why {
                    return Err(invalid(format!(
                        "device='gpu' does not yet support {why} for SGS; use device='cpu' or 'auto'"
                    )));
                }
                true
            }
            simulation::Device::Auto => gpu_why.is_none() && simulation::gpu_available(),
        };
        if let Some(lattice) = lattice {
            let rows: Option<Vec<Vec<f64>>> = secondary.as_ref().map(|(fitted, rows)| {
                rows.iter()
                    .map(|r| r.iter().map(|&v| fitted.forward(v)).collect())
                    .collect()
            });
            let correlation = secondary
                .as_ref()
                .map_or(0.0, |(fitted, _)| fitted.correlation);
            let shared = simulation::SharedSgs {
                lattice: &lattice,
                search: &search,
                levels: None,
                seed,
            };
            if use_gpu {
                let gpu_mem = memory.map(|m| m as u64).unwrap_or(0);
                return py
                    .detach(|| {
                        let collocated = rows.as_deref().map(|scores| simulation::Collocated {
                            scores,
                            correlation,
                        });
                        simulation::sgs_shared_gpu_summary(
                            &d.locs,
                            &d.values,
                            d.weights.as_deref(),
                            d.holes.as_deref(),
                            d.domains.as_deref().zip(of_realization(&nodes, 0)),
                            &self.variogram,
                            &shared,
                            n,
                            collocated.as_ref(),
                            local.as_ref(),
                            &options,
                            gpu_mem,
                        )
                    })
                    .map(|s| {
                        SimulationSummary(
                            s,
                            upscale.labels.clone(),
                            self.unit.clone(),
                            tonnes.clone(),
                        )
                    })
                    .map_err(err);
            }
            let kept = options.keep.kept(n).len();
            let size = simulation::shared_batch(
                lattice.len(),
                n,
                options.cutoffs.len(),
                options.stores(),
                kept,
                budget,
            )
            .map_err(err)?;
            let batch = batch.map_or(size, |b| b.max(1));
            return py
                .detach(|| {
                    let collocated = rows.as_deref().map(|scores| simulation::Collocated {
                        scores,
                        correlation,
                    });
                    simulation::continuous_in_batches(
                        n,
                        &options,
                        batch,
                        |range| {
                            simulation::sgs_shared(
                                &d.locs,
                                &d.values,
                                d.weights.as_deref(),
                                d.holes.as_deref(),
                                d.domains.as_deref().zip(of_realization(&nodes, 0)),
                                trend,
                                &self.variogram,
                                &shared,
                                range,
                                collocated.as_ref(),
                                local.as_ref(),
                            )
                        },
                        |b, i| upscale.of(b.realization(i)),
                    )
                })
                .map(|s| {
                    SimulationSummary(s, upscale.labels.clone(), self.unit.clone(), tonnes.clone())
                })
                .map_err(err);
        }
        let rows = upscale.len(grid.len());
        let in_flight = simulation::in_flight(
            options.bytes(rows, n),
            grid.len() as u64 * sequential_node_bytes(search.len()) + 8 * rows as u64,
            budget,
            n,
        )
        .map_err(err)?;
        py.detach(|| {
            simulation::continuous_bounded(n, &options, in_flight, |k| {
                let params = SgsParams {
                    search: search.clone(),
                    seed: boitata_core::rng::realization_seed(seed, k as u64),
                };
                let domains = d.domains.as_deref().zip(of_realization(&nodes, k));
                match &secondary {
                    None => simulation::sgs_in(
                        &d.locs,
                        &d.values,
                        d.weights.as_deref(),
                        d.holes.as_deref(),
                        domains,
                        trend,
                        &grid,
                        &self.variogram,
                        &params,
                        local.as_ref(),
                    ),
                    Some((fitted, rows)) => simulation::cosgs(
                        &d.locs,
                        &d.values,
                        d.weights.as_deref(),
                        d.holes.as_deref(),
                        domains,
                        trend,
                        &grid,
                        &self.variogram,
                        &params,
                        local.as_ref(),
                        fitted,
                        &rows[k % rows.len()],
                    ),
                }
                .and_then(|r| upscale.of(r.values))
            })
        })
        .map(|s| SimulationSummary(s, upscale.labels.clone(), self.unit.clone(), tonnes.clone()))
        .map_err(err)
    }
}

/// Direct sequential simulation: SGS in data units, with no normal-score
/// transform of the kriged field.
///
/// Each node is simple kriged from the raw values of its neighbors, with
/// its domain's declustered mean as the known mean. `variogram` is the
/// variogram of the values: within each domain its nugget and sills are
/// rescaled so that the total sill equals the domain's declustered
/// variance, keeping its shape and relative nugget. The node is then drawn
/// from the domain's declustered histogram, as the back-transform of a
/// Gaussian ``m + s·z`` whose back-transformed mean and variance are the
/// kriged ones. A kriged pair that no such draw reaches, such as a mean
/// beyond the data or a large variance near the tails, takes the nearest
/// reachable pair; `simulate` warns with the fraction of such nodes.
/// Each draw matches the kriged mean and variance, not the shape of the
/// histogram: on skewed grades with a large nugget, low means take wide
/// draws and the realizations hold too many extreme grades, which
/// `correct_distribution` maps back to the histogram.
///
/// `search` is a Search, or a sequence of them as passes, as in SGS. With a
/// `trend` at `fit` (a locally varying mean), the residuals ``values - trend``
/// are simple kriged with mean 0 and `variogram` is the variogram of those
/// residuals, rescaled to each domain's declustered residual variance; each
/// node is drawn from its domain's residual histogram and added to the node's
/// trend. With `domains` at `fit`, Search.soft lets the raw grades (or
/// residuals) of other domains inform a node within the soft distance, and
/// `high_grade` compares grades with its threshold, kriging a clamped
/// neighbor as the threshold (minus its trend).
#[derive(Serialize, Deserialize)]
#[pyclass(module = "boitata", name = "DSS")]
pub struct Dss {
    variogram: CoreVariogram,
    search: Vec<Search>,
    /// Labels of the fitted domains, indexed by code.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    domains: Option<Vec<Label>>,
    /// Correlation of the standardized primary and secondary, when fitted
    /// with a secondary variable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    correlation: Option<f64>,
    #[serde(skip)]
    data: Option<Data>,
    /// Unit of the fitted values, carried by the summaries.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    unit: Option<String>,
    /// Length unit of the variogram and search.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    length_unit: Option<String>,
    /// Length unit of the fitted coordinates.
    #[serde(skip)]
    coords_unit: Option<String>,
    coords_crs: Option<String>,
}

#[pymethods]
impl Dss {
    /// Writes arrays as Parquet columns and parameters as JSON in the file
    /// metadata; `from_parquet` reads it back.
    fn to_parquet(&self, path: std::path::PathBuf) -> PyResult<()> {
        crate::persist::to_parquet(<Self as pyo3::PyClass>::NAME, self, &path)
    }

    /// Reads `to_parquet` output; raises InvalidInput on another class's file
    /// or a newer format.
    #[staticmethod]
    fn from_parquet(path: std::path::PathBuf) -> PyResult<Self> {
        crate::persist::from_parquet(<Self as pyo3::PyClass>::NAME, &path)
    }

    fn _state(&self) -> PyResult<(String, Option<crate::persist::Columns>)> {
        crate::persist::state(<Self as pyo3::PyClass>::NAME, self)
    }

    fn _meta(&self) -> PyResult<String> {
        crate::persist::meta(<Self as pyo3::PyClass>::NAME, self)
    }

    #[staticmethod]
    fn _from_state(meta: &str, columns: Option<crate::persist::Columns>) -> PyResult<Self> {
        crate::persist::from_state(<Self as pyo3::PyClass>::NAME, meta, columns)
    }

    #[new]
    fn new(variogram: Variogram, search: &Bound<PyAny>) -> PyResult<Self> {
        let sill = variogram.0.total_sill();
        if !(sill.is_finite() && sill > 0.0 && variogram.0.is_stationary()) {
            return Err(invalid("DSS needs a variogram with a finite positive sill"));
        }
        let length_unit = parameters_unit(&variogram, &crate::estimation::searches(search)?)?;
        Ok(Self {
            length_unit,
            coords_unit: None,
            coords_crs: None,
            variogram: variogram.0,
            search: plain_searches(search, "DSS")?,
            domains: None,
            correlation: None,
            data: None,
            unit: None,
        })
    }

    /// Correlation of the standardized primary and secondary used in
    /// collocated co-DSS; None when fitted without `secondary`.
    #[getter]
    fn correlation(&self) -> Option<f64> {
        self.correlation
    }

    /// The variogram given at construction.
    #[getter]
    fn variogram(&self) -> Variogram {
        shown(&self.variogram, &self.length_unit)
    }

    /// The search passes given at construction.
    #[getter]
    fn search(&self) -> Vec<Search> {
        self.search.clone()
    }

    /// Number of fitted samples; None before `fit`.
    #[getter]
    fn n_samples(&self) -> Option<usize> {
        self.data.as_ref().map(|d| d.values.len())
    }

    /// The search pass of every target, as in SGS.passes.
    ///
    /// Parameters
    /// ----------
    /// targets : array_like or BlockModel
    /// anisotropy : LocalAnisotropy, optional
    ///     As in `simulate`.
    /// domains : array_like or label, optional
    ///     As in `simulate`.
    /// domain_column : str, optional
    ///     As in `simulate`.
    ///
    /// Returns
    /// -------
    /// ndarray
    ///     The pass, 1-based; NaN where no search finds enough data, and
    ///     `simulate` uses the last.
    #[pyo3(signature = (targets, *, anisotropy=None, domains=None, domain_column=None))]
    fn passes<'py>(
        &self,
        py: Python<'py>,
        targets: &Bound<PyAny>,
        anisotropy: Option<PyRef<crate::lva::LocalAnisotropy>>,
        domains: Option<&Bound<PyAny>>,
        domain_column: Option<&str>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let d = self.data.as_ref().ok_or_else(not_fitted)?;
        let grid = crate::estimation::leveled(targets, d.locs.iter().copied())?;
        let domains = domain_arg(targets, domains, domain_column)?;
        let nodes = node_domains(
            self.domains.as_deref(),
            domains.as_ref(),
            grid.len(),
            "passes",
        )?;
        let search = resolved(&self.search, self.domains.as_deref())?;
        let local = anisotropy.map(|a| a.at_targets(&grid));
        let passes = py
            .detach(|| {
                simulation::sgs_passes(
                    &d.locs,
                    &d.values,
                    d.holes.as_deref(),
                    zoned(d, &nodes),
                    &grid,
                    &self.variogram,
                    &search,
                    local.as_ref(),
                )
            })
            .map_err(err)?;
        let passes = passes
            .into_iter()
            .map(|p| p.map_or(f64::NAN, |p| (p + 1) as f64));
        Ok(array1(py, passes.collect()))
    }

    /// Takes the conditioning data. Samples sharing a location keep the
    /// first, with a warning naming their `holes`.
    ///
    /// Parameters
    /// ----------
    /// coords : array_like, shape (n, 2) or (n, 3), PointSet or BlockModel
    /// values : array_like, shape (n,), or str
    ///     Values, or the column of `coords` holding them; so for `weights`,
    ///     `holes` and `trend`.
    /// weights : array_like or str, optional
    ///     Declustering weights, for each domain's histogram, mean and
    ///     variance.
    /// holes : array_like or str, optional
    ///     Drill-hole ids or names, for `max_per_hole`.
    /// trend : array_like or str, optional
    ///     Locally varying mean at the data, from any model or estimator;
    ///     `simulate` then needs the trend at the targets.
    /// domains : array_like or label, optional
    ///     Domain label of each sample, or one label for all: strings,
    ///     numbers or booleans. Each domain has its own histogram, mean and
    ///     rescaled variogram.
    /// domain_column : str, optional
    ///     The column of `coords` holding the domains, instead of `domains`.
    /// secondary : array_like or str, optional
    ///     A secondary variable at the data, for collocated co-DSS:
    ///     `simulate` then needs it at every target. Each node's kriged
    ///     mean and variance become those of the collocated simple
    ///     cokriging, in standardized units, of its neighbors and the
    ///     secondary at the node, under the Markov model (the
    ///     cross-covariance is `correlation` times the primary
    ///     covariance), and the node is drawn from the histogram with that
    ///     mean and variance. The primary is standardized by its domain's
    ///     declustered mean and variance, the secondary by its own at the
    ///     data.
    /// correlation : float, optional
    ///     Correlation of the standardized primary and secondary, in
    ///     [-1, 1]; by default their weighted correlation at the data. 0
    ///     simulates as without `secondary`.
    ///
    /// Raises
    /// ------
    /// InvalidInput
    ///     If the values of a domain do not vary, a Search.soft names a
    ///     domain without samples or has no `domains` to work on, both
    ///     `domains` and `domain_column` are given, or `correlation` comes
    ///     without `secondary` or outside [-1, 1].
    #[pyo3(signature = (coords, values, *, weights=None, holes=None, trend=None, domains=None, domain_column=None, secondary=None, correlation=None))]
    #[allow(clippy::too_many_arguments)]
    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        coords: &Bound<PyAny>,
        values: &Bound<PyAny>,
        weights: Option<&Bound<PyAny>>,
        holes: Option<&Bound<PyAny>>,
        trend: Option<&Bound<PyAny>>,
        domains: Option<&Bound<PyAny>>,
        domain_column: Option<&str>,
        secondary: Option<&Bound<PyAny>>,
        correlation: Option<f64>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        if correlation.is_some() && secondary.is_none() {
            return Err(invalid("correlation needs secondary"));
        }
        slf.unit = crate::units::of(values, Some(coords))?;
        slf.coords_unit = crate::units::length_of(coords)?;
        slf.coords_crs = crate::units::crs_of(coords)?;
        boitata_core::units::same_length_unit(
            (
                "the variogram and search lengths",
                slf.length_unit.as_deref(),
            ),
            ("samples", slf.coords_unit.as_deref()),
        )
        .map_err(invalid)?;
        let (d, fitted) = data(
            coords,
            values,
            weights,
            holes,
            trend,
            domains,
            domain_column,
            secondary,
            None,
            &slf.search,
        )?;
        slf.correlation = match &d.secondary {
            None => None,
            Some(s) => {
                let dss = simulation::Dss::new(
                    &d.locs,
                    &d.values,
                    d.weights.as_deref(),
                    d.holes.as_deref(),
                    d.domains.as_deref(),
                    d.trend.as_deref(),
                    &slf.variogram,
                )
                .map_err(err)?;
                Some(dss.secondary(s, correlation).map_err(err)?.correlation)
            }
        };
        slf.data = Some(d);
        slf.domains = fitted;
        Ok(slf)
    }

    /// Summary of `n` realizations at `targets`, each seeded from `seed` and
    /// its index.
    ///
    /// Parameters
    /// ----------
    /// targets : array_like or BlockModel
    /// n : int, default 100
    /// seed : int, default 0
    /// cutoffs : sequence of float or str, optional
    ///     Grades for the probability and mean at or above, in the unit of the
    ///     values or as text such as ``"0.5 g/t"``.
    /// quantiles : sequence of float, optional
    ///     Probabilities for the values at quantiles.
    /// tolerances : sequence of float, optional
    ///     Relative tolerances for `SimulationSummary.precision`, as in
    ///     SGS.simulate.
    /// keep : bool or sequence of int, default False
    ///     Keep all realizations, or those indices, as an
    ///     ``(n, targets)`` array.
    /// anisotropy : LocalAnisotropy, optional
    ///     Orients each node's variogram and search.
    /// blocks : BlockModel, optional
    ///     Coarser blocks each realization is averaged to, weighted by node
    ///     volume, and summarized at; nodes outside every block are
    ///     ignored and a block holding no node is an error.
    /// window : tuple of float, optional
    ///     ``(dx, dy, dz)`` box centered on each row (the blocks when given,
    ///     else the targets), summarized at the average of the rows whose
    ///     center it holds, as in SGS.simulate.
    /// groups : array_like or str, optional
    ///     Label of each row, or a column name: one summary row per
    ///     distinct label, in ``numpy.unique`` order, as in SGS.simulate.
    /// trend : array_like or str, optional
    ///     Needed when fitted with a trend: the locally varying mean at the
    ///     targets, as an array or the name of a column of PointSet or
    ///     BlockModel targets.
    /// domains : array_like or label, optional
    ///     Needed when fitted with domains: labels of the targets, one label
    ///     for all, or an ``(n, targets)`` array of simulated domains,
    ///     realization ``k`` of the grades simulated within row ``k``. A
    ///     target in a domain without samples raises InvalidInput.
    /// domain_column : str, optional
    ///     The column of PointSet or BlockModel targets holding the domains.
    /// secondary : array_like or str, optional
    ///     Needed when fitted with one: the secondary variable at the
    ///     targets, the name of a column of PointSet or BlockModel targets,
    ///     or an ``(n, targets)`` array such as the `realizations` of a
    ///     simulation of the secondary, realization ``k`` then cosimulated
    ///     with row ``k``.
    /// grade_tonnage_cutoffs, density, tonnage, categories : optional
    ///     Grade–tonnage curves per realization, as in SGS.simulate.
    /// path : {"shared", "random"}, optional
    ///     "shared" walks one multigrid path for every realization on a
    ///     regular or masked BlockModel, so each node's neighbors and kriging
    ///     weights are found once for a batch of realizations; "random" draws
    ///     a new random path per realization. The default is "shared" where
    ///     it can run and "random" otherwise (points, local anisotropy,
    ///     domains, a secondary variable, a trend, octant or sector searches,
    ///     min_holes, soft boundaries); "shared" raises InvalidInput there.
    /// batch : int, optional
    ///     On a shared path, the realizations simulated together; by default
    ///     as many as fit in `memory`. The realizations do not depend on it.
    /// memory : int or float, optional
    ///     Bytes the run may take, at least 1; default 70 % of the memory
    ///     available now. It bounds the realizations simulated at once;
    ///     a run whose single realization does not fit raises InvalidInput.
    ///     The realizations do not depend on it.
    ///
    /// Returns
    /// -------
    /// SimulationSummary
    ///
    /// Warns
    /// -----
    /// UserWarning
    ///     With the fraction of nodes whose kriged mean and variance no draw
    ///     from the histogram reaches, drawn from the nearest reachable pair.
    #[pyo3(signature = (targets, *, n=100, seed=0, cutoffs=None, quantiles=vec![], tolerances=vec![], keep=None, anisotropy=None, blocks=None, window=None, groups=None, trend=None, domains=None, domain_column=None, secondary=None, grade_tonnage_cutoffs=None, density=None, tonnage=None, categories=None, path=None, batch=None, memory=None, device=None))]
    #[allow(clippy::too_many_arguments)]
    fn simulate(
        &self,
        py: Python,
        targets: &Bound<PyAny>,
        n: usize,
        seed: u64,
        cutoffs: Option<&Bound<PyAny>>,
        quantiles: Vec<f64>,
        tolerances: Vec<f64>,
        keep: Option<&Bound<PyAny>>,
        anisotropy: Option<PyRef<crate::lva::LocalAnisotropy>>,
        blocks: Option<PyRef<PyBlockModel>>,
        window: Option<Vec<f64>>,
        groups: Option<&Bound<PyAny>>,
        trend: Option<&Bound<PyAny>>,
        domains: Option<&Bound<PyAny>>,
        domain_column: Option<&str>,
        secondary: Option<&Bound<PyAny>>,
        grade_tonnage_cutoffs: Option<&Bound<PyAny>>,
        density: Option<&Bound<PyAny>>,
        tonnage: Option<&Bound<PyAny>>,
        categories: Option<&Bound<PyAny>>,
        path: Option<&str>,
        batch: Option<usize>,
        memory: Option<f64>,
        device: Option<&str>,
    ) -> PyResult<SimulationSummary> {
        let dev = resolve_device(device)?;
        let grade = self.unit.as_deref();
        let cutoffs = cutoffs
            .map(|c| crate::units::values(c, grade, "cutoffs"))
            .transpose()?
            .unwrap_or_default();
        let grade_tonnage_cutoffs = grade_tonnage_cutoffs
            .map(|c| crate::units::values(c, grade, "grade_tonnage_cutoffs"))
            .transpose()?;
        let d = self.data.as_ref().ok_or_else(not_fitted)?;
        boitata_core::units::same_length_unit(
            ("samples", self.coords_unit.as_deref()),
            ("targets", crate::units::length_of(targets)?.as_deref()),
        )
        .map_err(invalid)?;
        crate::units::check_crs(self.coords_crs.as_deref(), targets, ("samples", "targets"))?;
        let grid = crate::estimation::leveled(targets, d.locs.iter().copied())?;
        let fitted = self.domains.as_deref();
        let domains = domain_arg(targets, domains, domain_column)?;
        let nodes = realization_domains(fitted, domains.as_ref(), grid.len(), n, "simulate")?;
        let search = resolved(&self.search, fitted)?;
        let at_nodes = trend_at(d, targets, grid.len(), trend)?;
        let tonnes = tonnes_unit(targets, blocks.as_deref(), density, tonnage)?;
        let (upscale, gt) = summary_rows(
            py,
            targets,
            &grid,
            grid.len(),
            blocks,
            window,
            groups,
            grade_tonnage_cutoffs,
            density,
            tonnage,
            categories,
        )?;
        let local = anisotropy.map(|a| a.at_targets(&grid));
        let options = ContinuousOptions {
            cutoffs,
            quantiles,
            keep: keep_arg(keep)?,
            tonnage: gt,
            tolerances,
        };
        let clamped = std::sync::atomic::AtomicUsize::new(0);
        let simulated = std::sync::atomic::AtomicUsize::new(0);
        let dss = simulation::Dss::new(
            &d.locs,
            &d.values,
            d.weights.as_deref(),
            d.holes.as_deref(),
            d.domains.as_deref(),
            d.trend.as_deref(),
            &self.variogram,
        )
        .map_err(err)?;
        let secondary = match secondary_rows(d, targets, grid.len(), n, secondary)? {
            None => None,
            Some((at_data, rows)) => {
                let fitted = dss.secondary(at_data, self.correlation).map_err(err)?;
                Some((fitted, rows))
            }
        };
        let lattice = leveled_lattice(targets, d.locs.iter().copied());
        let unsupported = match (&lattice, &local, &secondary) {
            (None, _, _) => Some("targets that are not a regular or masked BlockModel"),
            (_, Some(_), _) => Some("local anisotropy"),
            (_, _, Some(_)) => Some("a secondary variable"),
            _ if d.domains.is_some() => Some("domains"),
            _ if d.trend.is_some() => Some("a trend"),
            _ => simulation::shared_unsupported(&search, false),
        };
        let lattice = match (path, unsupported) {
            (Some("random"), _) | (None, Some(_)) => None,
            (None | Some("shared"), None) => lattice,
            (Some("shared"), Some(why)) => {
                return Err(invalid(format!(
                    "path='shared' does not support {why}; use path='random'"
                )));
            }
            (Some(other), _) => {
                return Err(invalid(format!(
                    "path must be 'shared' or 'random', got {other:?}"
                )));
            }
        };
        let rows = upscale.len(grid.len());
        let gpu_mem = memory.map(|m| m as u64).unwrap_or(0);
        let budget = memory_budget(py, memory)?;
        let gpu_why = match &lattice {
            None => Some(
                "random-path simulation (requires regular or masked BlockModel with shared path)",
            ),
            Some(_) => dss.gpu_unsupported(
                &search,
                &options,
                local.is_some(),
                secondary.is_some(),
                !upscale.is_identity(),
            ),
        };
        let use_gpu = match dev {
            simulation::Device::Cpu => false,
            simulation::Device::Gpu => {
                if let Some(why) = gpu_why {
                    return Err(invalid(format!(
                        "device='gpu' does not yet support {why} for DSS; use device='cpu' or 'auto'"
                    )));
                }
                true
            }
            simulation::Device::Auto => gpu_why.is_none() && simulation::gpu_available(),
        };
        let summary = if let Some(lattice) = lattice {
            let shared = simulation::SharedSgs {
                lattice: &lattice,
                search: &search,
                levels: None,
                seed,
            };
            if use_gpu {
                return py
                    .detach(|| dss.simulate_shared_gpu(&shared, n, &options, gpu_mem))
                    .map(|s| {
                        SimulationSummary(
                            s,
                            upscale.labels.clone(),
                            self.unit.clone(),
                            tonnes.clone(),
                        )
                    })
                    .map_err(err);
            }
            let size = simulation::in_flight(
                options.bytes(rows, n),
                grid.len() as u64 * 8 + 8 * rows as u64,
                budget,
                n,
            )
            .map_err(err)?;
            py.detach(|| {
                simulation::continuous_in_batches(
                    n,
                    &options,
                    batch.map_or(size, |b| b.max(1)),
                    |range| {
                        let b = dss.simulate_shared(&shared, range)?;
                        clamped.fetch_add(b.clamped, std::sync::atomic::Ordering::Relaxed);
                        Ok(b)
                    },
                    |b, i| {
                        let values = b.realization(i);
                        let done = values.iter().filter(|v| !v.is_nan()).count();
                        simulated.fetch_add(done, std::sync::atomic::Ordering::Relaxed);
                        upscale.of(values)
                    },
                )
            })
            .map_err(err)?
        } else {
            let in_flight = simulation::in_flight(
                options.bytes(rows, n),
                grid.len() as u64 * sequential_node_bytes(search.len()) + 8 * rows as u64,
                budget,
                n,
            )
            .map_err(err)?;
            py.detach(|| {
                simulation::continuous_bounded(n, &options, in_flight, |k| {
                    let params = SgsParams {
                        search: search.clone(),
                        seed: boitata_core::rng::realization_seed(seed, k as u64),
                    };
                    let nodes = of_realization(&nodes, k);
                    let r = match &secondary {
                        None => {
                            dss.simulate(nodes, at_nodes.as_deref(), &grid, &params, local.as_ref())
                        }
                        Some((fitted, rows)) => dss.cosimulate(
                            nodes,
                            at_nodes.as_deref(),
                            &grid,
                            &params,
                            local.as_ref(),
                            fitted,
                            &rows[k % rows.len()],
                        ),
                    }?;
                    clamped.fetch_add(r.clamped, std::sync::atomic::Ordering::Relaxed);
                    let done = r.values.iter().filter(|v| !v.is_nan()).count();
                    simulated.fetch_add(done, std::sync::atomic::Ordering::Relaxed);
                    upscale.of(r.values)
                })
            })
            .map_err(err)?
        };
        let clamped = clamped.into_inner();
        if clamped > 0 {
            let share = 100.0 * clamped as f64 / simulated.into_inner() as f64;
            let message = format!(
                "{share:.2}% of simulated nodes had a kriged mean and variance no draw reaches; \
                 drew them from the nearest reachable pair"
            );
            crate::warn(py, message)?;
        }
        Ok(SimulationSummary(
            summary,
            upscale.labels,
            self.unit.clone(),
            tonnes,
        ))
    }
}

/// The domains of the data and of `nodes`, when fitted with them.
fn zoned<'a>(d: &'a Data, nodes: &'a Option<Vec<u32>>) -> Option<simulation::Domains<'a>> {
    d.domains.as_deref().zip(nodes.as_deref())
}

/// A Search, or a list of them from files written before SGS took passes.
fn one_or_more<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<Search>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Form {
        One(Box<Search>),
        More(Vec<Search>),
    }
    Ok(match Form::deserialize(d)? {
        Form::One(s) => vec![*s],
        Form::More(s) => s,
    })
}

/// Turning-bands simulation conditioned by kriging; same conventions as SGS,
/// trend and domains included.
///
/// With `domains` at `fit`, each domain is transformed on its own, as in
/// SGS, and every domain shares the bands of a realization. A node is
/// conditioned by kriging the residuals of the data of its domain, and of
/// other domains within Search.soft, each of those as its grade (and trend)
/// transformed through the node's domain; the node is back-transformed
/// through its domain's transform.
#[derive(Serialize, Deserialize)]
#[pyclass(module = "boitata", name = "TurningBands")]
pub struct TurningBands {
    variogram: CoreVariogram,
    bands: usize,
    step: Option<f64>,
    search: Option<Search>,
    #[serde(default = "classes")]
    classes: usize,
    /// Labels of the fitted domains, indexed by code.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    domains: Option<Vec<Label>>,
    #[serde(skip)]
    data: Option<Data>,
    /// Unit of the fitted values, carried by the summaries.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    unit: Option<String>,
    /// Length unit of the variogram and search.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    length_unit: Option<String>,
    /// Length unit of the fitted coordinates.
    #[serde(skip)]
    coords_unit: Option<String>,
    coords_crs: Option<String>,
}

#[pymethods]
impl TurningBands {
    /// Writes arrays as Parquet columns and parameters as JSON in the file
    /// metadata; `from_parquet` reads it back.
    fn to_parquet(&self, path: std::path::PathBuf) -> PyResult<()> {
        crate::persist::to_parquet(<Self as pyo3::PyClass>::NAME, self, &path)
    }

    /// Reads `to_parquet` output; raises InvalidInput on another class's file
    /// or a newer format.
    #[staticmethod]
    fn from_parquet(path: std::path::PathBuf) -> PyResult<Self> {
        crate::persist::from_parquet(<Self as pyo3::PyClass>::NAME, &path)
    }

    fn _state(&self) -> PyResult<(String, Option<crate::persist::Columns>)> {
        crate::persist::state(<Self as pyo3::PyClass>::NAME, self)
    }

    fn _meta(&self) -> PyResult<String> {
        crate::persist::meta(<Self as pyo3::PyClass>::NAME, self)
    }

    #[staticmethod]
    fn _from_state(meta: &str, columns: Option<crate::persist::Columns>) -> PyResult<Self> {
        crate::persist::from_state(<Self as pyo3::PyClass>::NAME, meta, columns)
    }

    /// The variogram given at construction.
    #[getter]
    fn variogram(&self) -> Variogram {
        shown(&self.variogram, &self.length_unit)
    }

    /// The conditioning search given at construction; None for the default.
    #[getter]
    fn search(&self) -> Option<Search> {
        self.search.clone()
    }

    /// Number of lines.
    #[getter]
    fn bands(&self) -> usize {
        self.bands
    }

    /// Number of fitted samples; None before `fit`.
    #[getter]
    fn n_samples(&self) -> Option<usize> {
        self.data.as_ref().map(|d| d.values.len())
    }

    /// `bands` lines, each discretized every `step` meters along the major axis
    /// (default: each nested structure on lines of its own, a fiftieth of its
    /// range apart; a run whose lines would take more than the `memory` of
    /// `simulate` raises InvalidInput). `search` is the
    /// neighborhood of the conditioning kriging (default: the 32 nearest
    /// data at any distance); a radius near the range skips nodes far from
    /// the data, where conditioning changes nothing. `classes` are the trend
    /// classes, as in SGS.
    #[new]
    #[pyo3(signature = (variogram, *, bands=300, step=None, search=None, classes=10))]
    fn new(
        variogram: Variogram,
        bands: usize,
        step: Option<f64>,
        search: Option<Search>,
        classes: usize,
    ) -> PyResult<Self> {
        if let Some(s) = &search {
            s.uncalibrated("TurningBands")?;
        }
        let length_unit = parameters_unit(&variogram, search.as_slice())?;
        Ok(Self {
            length_unit,
            coords_unit: None,
            coords_crs: None,
            variogram: variogram.0,
            bands,
            step,
            search,
            classes,
            domains: None,
            data: None,
            unit: None,
        })
    }

    /// Takes the conditioning data. Samples sharing a location keep the
    /// first, with a warning naming their `holes`.
    ///
    /// Parameters
    /// ----------
    /// coords : array_like, shape (n, 2) or (n, 3), PointSet or BlockModel
    /// values : array_like, shape (n,), or str
    ///     Values, or the column of `coords` holding them; so for `weights`,
    ///     `holes` and `trend`.
    /// weights : array_like or str, optional
    ///     Declustering weights, for every normal score.
    /// holes : array_like or str, optional
    ///     Drill-hole ids or names, for `max_per_hole`.
    /// trend : array_like or str, optional
    ///     Trend at the data, from any model or estimator; `simulate` then
    ///     needs the trend at the targets.
    /// domains : array_like or label, optional
    ///     Domain label of each sample, or one label for all: strings,
    ///     numbers or booleans. Samples sharing a location in different
    ///     domains are all kept.
    /// domain_column : str, optional
    ///     The column of `coords` holding the domains, instead of `domains`.
    ///
    /// Raises
    /// ------
    /// InvalidInput
    ///     If a Search.soft names a domain without samples, or has no
    ///     `domains` to work on, or both `domains` and `domain_column` are
    ///     given.
    #[pyo3(signature = (coords, values, *, weights=None, holes=None, trend=None, domains=None, domain_column=None))]
    #[allow(clippy::too_many_arguments)]
    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        coords: &Bound<PyAny>,
        values: &Bound<PyAny>,
        weights: Option<&Bound<PyAny>>,
        holes: Option<&Bound<PyAny>>,
        trend: Option<&Bound<PyAny>>,
        domains: Option<&Bound<PyAny>>,
        domain_column: Option<&str>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        slf.unit = crate::units::of(values, Some(coords))?;
        slf.coords_unit = crate::units::length_of(coords)?;
        slf.coords_crs = crate::units::crs_of(coords)?;
        boitata_core::units::same_length_unit(
            (
                "the variogram and search lengths",
                slf.length_unit.as_deref(),
            ),
            ("samples", slf.coords_unit.as_deref()),
        )
        .map_err(invalid)?;
        let (d, fitted) = data(
            coords,
            values,
            weights,
            holes,
            trend,
            domains,
            domain_column,
            None,
            Some(slf.classes),
            slf.search.as_slice(),
        )?;
        slf.data = Some(d);
        slf.domains = fitted;
        Ok(slf)
    }

    /// Summary of `n` realizations; same options as `SGS.simulate`.
    /// `domains`, needed when fitted with them, labels the targets, or is one
    /// label for all; a target in a domain without samples raises
    /// InvalidInput. Simulated domains, an ``(n, targets)`` array, give
    /// realization ``k`` of the grades the domains of row ``k``;
    /// `domain_column` as in `SGS.simulate`. `memory`, the bytes the run may
    /// take (at least 1, default 70 % of the memory available now), holds
    /// the bands of every realization, then as many realizations at a time
    /// as fit beside them and the summary; a run whose bands or single
    /// realization do not fit raises InvalidInput. Realizations do not
    /// depend on `memory`. Turning bands sum stationary line processes, so
    /// `anisotropy` (a `LocalAnisotropy`) raises InvalidInput: simulate
    /// with `SGS` or `DSS` instead, which take it on any path. `device`,
    /// ``"cpu"`` (default), ``"gpu"``, or ``"auto"``, selects execution
    /// hardware (falling back to `default_device()` when omitted).
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (targets, *, n=100, seed=0, cutoffs=None, quantiles=vec![], tolerances=vec![], keep=None, anisotropy=None, blocks=None, window=None, groups=None, trend=None, domains=None, domain_column=None, grade_tonnage_cutoffs=None, density=None, tonnage=None, categories=None, memory=None, device=None))]
    fn simulate(
        &self,
        py: Python,
        targets: &Bound<PyAny>,
        n: usize,
        seed: u64,
        cutoffs: Option<&Bound<PyAny>>,
        quantiles: Vec<f64>,
        tolerances: Vec<f64>,
        keep: Option<&Bound<PyAny>>,
        anisotropy: Option<&Bound<PyAny>>,
        blocks: Option<PyRef<PyBlockModel>>,
        window: Option<Vec<f64>>,
        groups: Option<&Bound<PyAny>>,
        trend: Option<&Bound<PyAny>>,
        domains: Option<&Bound<PyAny>>,
        domain_column: Option<&str>,
        grade_tonnage_cutoffs: Option<&Bound<PyAny>>,
        density: Option<&Bound<PyAny>>,
        tonnage: Option<&Bound<PyAny>>,
        categories: Option<&Bound<PyAny>>,
        memory: Option<f64>,
        device: Option<&str>,
    ) -> PyResult<SimulationSummary> {
        let dev = resolve_device(device)?;
        if anisotropy.is_some() {
            return Err(invalid(
                "turning bands assume one stationary covariance and cannot follow a \
                 local anisotropy; simulate with SGS or DSS, which take `anisotropy`",
            ));
        }
        let grade = self.unit.as_deref();
        let cutoffs = cutoffs
            .map(|c| crate::units::values(c, grade, "cutoffs"))
            .transpose()?
            .unwrap_or_default();
        let grade_tonnage_cutoffs = grade_tonnage_cutoffs
            .map(|c| crate::units::values(c, grade, "grade_tonnage_cutoffs"))
            .transpose()?;
        let d = self.data.as_ref().ok_or_else(not_fitted)?;
        boitata_core::units::same_length_unit(
            ("samples", self.coords_unit.as_deref()),
            ("targets", crate::units::length_of(targets)?.as_deref()),
        )
        .map_err(invalid)?;
        crate::units::check_crs(self.coords_crs.as_deref(), targets, ("samples", "targets"))?;
        let grid = crate::estimation::leveled(targets, d.locs.iter().copied())?;
        let fitted = self.domains.as_deref();
        let domains = domain_arg(targets, domains, domain_column)?;
        let nodes = realization_domains(fitted, domains.as_ref(), grid.len(), n, "simulate")?;
        let at_nodes = trend_at(d, targets, grid.len(), trend)?;
        let params = self.params(seed, self.resolved()?, memory_budget(py, memory)?);
        let tonnes = tonnes_unit(targets, blocks.as_deref(), density, tonnage)?;
        let (upscale, gt) = summary_rows(
            py,
            targets,
            &grid,
            grid.len(),
            blocks,
            window,
            groups,
            grade_tonnage_cutoffs,
            density,
            tonnage,
            categories,
        )?;
        let options = ContinuousOptions {
            cutoffs,
            quantiles,
            keep: keep_arg(keep)?,
            tonnage: gt,
            tolerances,
        };
        let varying_domains = nodes.as_ref().is_some_and(|rows| rows.len() > 1);
        let gpu_why = simulation::gpu::turning_bands_gpu_unsupported(
            &self.variogram,
            &params,
            &options,
            d.trend.is_some() || at_nodes.is_some(),
            varying_domains,
            !upscale.is_identity(),
        );
        let use_gpu = match dev {
            simulation::Device::Cpu => false,
            simulation::Device::Gpu => {
                if let Some(why) = gpu_why {
                    return Err(invalid(format!(
                        "device='gpu' does not yet support {why} for TurningBands; use device='cpu' or 'auto'"
                    )));
                }
                true
            }
            simulation::Device::Auto => gpu_why.is_none() && simulation::gpu_available(),
        };
        if use_gpu {
            let target_domains = nodes
                .as_ref()
                .and_then(|rows| rows.first())
                .map(Vec::as_slice);
            let mut gpu_params = params;
            gpu_params.memory = memory.map(|m| m as u64).unwrap_or(0);
            return py
                .detach(|| {
                    simulation::turning_bands_gpu_summary(
                        &d.locs,
                        &d.values,
                        d.weights.as_deref(),
                        d.holes.as_deref(),
                        d.domains.as_deref(),
                        &grid,
                        target_domains,
                        &self.variogram,
                        &gpu_params,
                        n,
                        &options,
                    )
                })
                .map(|s| {
                    SimulationSummary(s, upscale.labels.clone(), self.unit.clone(), tonnes.clone())
                })
                .map_err(err);
        }
        let (lo, hi) = simulation::bounds(&grid);
        py.detach(|| {
            let ensemble = simulation::TurningBandsEnsemble::new(
                &d.locs,
                &d.values,
                d.weights.as_deref(),
                d.holes.as_deref(),
                d.domains.as_deref(),
                d.trend.as_deref().map(|t| (t, self.classes)),
                lo,
                hi,
                &self.variogram,
                &params,
                n,
            )?;
            if upscale.is_identity() {
                let domains = |k| of_realization(&nodes, k);
                return ensemble.summary_of(&grid, domains, at_nodes.as_deref(), &options);
            }
            let batch = ensemble.batch(grid.len(), upscale.len(grid.len()), &options)?;
            simulation::continuous_batched(n, &options, batch, |ks| {
                ensemble
                    .realizations(
                        ks,
                        &grid,
                        |k| of_realization(&nodes, k),
                        at_nodes.as_deref(),
                    )?
                    .into_iter()
                    .map(|r| upscale.of(r))
                    .collect()
            })
        })
        .map(|s| SimulationSummary(s, upscale.labels.clone(), self.unit.clone(), tonnes.clone()))
        .map_err(err)
    }

    /// Summary of `n` realizations over the block model file `path`, written
    /// to `out` chunk by chunk with the input columns: `mean`, `variance`,
    /// `p_above_<c>` and `mean_above_<c>` per cutoff, `q<p>` per quantile, and
    /// `realization_<k>` for each realization kept with `keep`.
    /// The same values as `simulate` on the whole model, in memory bounded by
    /// `rows` blocks plus the bands. Returns each realization's global
    /// `realization_mean` and ``(n, cutoffs)`` `realization_above`.
    ///
    /// Parameters
    /// ----------
    /// keep : bool or sequence of int, default False
    ///     Realizations written beside the summary as ``realization_<k>``:
    ///     none, all, or these 0-based indices.
    /// domains : array_like or label, optional
    ///     Needed when fitted with them: labels of the blocks in file order,
    ///     or one label for all.
    /// domain_column : str, optional
    ///     Instead of `domains`, the column of `path` holding them.
    /// trend : str, optional
    ///     Needed when fitted with a trend: the column of `path` holding it,
    ///     with no nulls. A kernel trend's `predict` is NaN beyond four
    ///     bandwidths of its data; fill those blocks first, e.g. with the
    ///     mean of the data.
    /// discretization : tuple of int, optional
    ///     Nodes per axis simulated in each block and averaged by volume, as
    ///     ``simulate(model.discretize(discretization), blocks=model)``;
    ///     default the centroid. A node takes its block's domain and trend.
    /// memory : int or float, optional
    ///     Bytes the run may take, at least 1; default 70 % of the memory
    ///     available now. It holds the bands and the realizations of a
    ///     chunk, and with `quantiles` caps `rows` per chunk; a run that
    ///     does not fit raises InvalidInput. The values do not depend on it.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (path, out, *, n=100, seed=0, cutoffs=None, quantiles=vec![], keep=None, rows=1_000_000, domains=None, domain_column=None, trend=None, discretization=None, memory=None))]
    fn simulate_to_parquet<'py>(
        &self,
        py: Python<'py>,
        path: std::path::PathBuf,
        out: std::path::PathBuf,
        n: usize,
        seed: u64,
        cutoffs: Option<&Bound<PyAny>>,
        quantiles: Vec<f64>,
        keep: Option<&Bound<PyAny>>,
        rows: usize,
        domains: Option<&Bound<PyAny>>,
        domain_column: Option<&str>,
        trend: Option<String>,
        discretization: Option<(usize, usize, usize)>,
        memory: Option<f64>,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let unit = self.unit.as_deref();
        let cutoffs = cutoffs
            .map(|c| crate::units::values(c, unit, "cutoffs"))
            .transpose()?
            .unwrap_or_default();
        let domains = match (domains, domain_column) {
            (Some(_), Some(_)) => return Err(invalid("give one of domains or domain_column")),
            (None, Some(c)) => Some(file_column(py, &path, c, rows)?),
            (d, None) => d.cloned(),
        };
        let domains = domains.as_ref();
        let d = self.data.as_ref().ok_or_else(not_fitted)?;
        let method = "simulate_to_parquet";
        match (&d.trend, &trend) {
            (Some(_), None) => return Err(invalid("fitted with a trend: give trend, its column")),
            (None, Some(_)) => return Err(invalid("trend needs trend at fit")),
            _ => {}
        }
        let discretization = discretization.map_or([1, 1, 1], |(x, y, z)| [x, y, z]);
        if discretization.contains(&0) {
            return Err(invalid("discretization must be positive"));
        }
        let total = boitata_io::BlockModelReader::open(&path)
            .map_err(|e| err(simulation::SimError::Io(e)))?
            .len();
        let blocks = if domains.is_some() { total } else { 0 };
        let nodes = node_domains(self.domains.as_deref(), domains, blocks, method)?;
        let params = self.params(seed, self.resolved()?, memory_budget(py, memory)?);
        let mut units = Vec::new();
        if let Some(u) = unit {
            let square = format!("({u})^2");
            units.push(("mean".to_string(), u.to_string()));
            units.push(("variance".to_string(), square));
            for c in &cutoffs {
                units.push((format!("mean_above_{c}"), u.to_string()));
                units.push((format!("p_above_{c}"), "ratio".to_string()));
            }
            units.extend(quantiles.iter().map(|q| (format!("q{q}"), u.to_string())));
            units.extend((0..n).map(|k| (format!("realization_{k}"), u.to_string())));
        }
        let options = ContinuousOptions {
            cutoffs,
            quantiles,
            keep: keep_arg(keep)?,
            tonnage: None,
            tolerances: vec![],
        };
        let global = py
            .detach(|| {
                simulation::turning_bands_to_parquet(
                    path,
                    out,
                    &d.locs,
                    &d.values,
                    d.weights.as_deref(),
                    d.holes.as_deref(),
                    zoned(d, &nodes),
                    d.trend
                        .as_deref()
                        .zip(trend.as_deref())
                        .map(|(t, column)| (t, self.classes, column)),
                    &self.variogram,
                    &params,
                    n,
                    &options,
                    rows,
                    discretization,
                    &units,
                )
            })
            .map_err(err)?;
        let result = pyo3::types::PyDict::new(py);
        result.set_item("realization_mean", array1(py, global.realization_mean))?;
        result.set_item(
            "realization_above",
            by_target(py, &global.realization_above, n),
        )?;
        Ok(result)
    }
}

impl TurningBands {
    /// The parameters with `search`, or the default search, and `memory`.
    fn params(
        &self,
        seed: u64,
        search: Option<estimation::Search>,
        memory: u64,
    ) -> TurningBandsParams {
        TurningBandsParams {
            n_bands: self.bands,
            step: self.step,
            seed,
            search: search.unwrap_or(TurningBandsParams::default().search),
            memory,
        }
    }

    /// The search with soft boundaries by domain code.
    fn resolved(&self) -> PyResult<Option<estimation::Search>> {
        let domains = self.domains.as_deref();
        self.search.as_ref().map(|s| s.resolve(domains)).transpose()
    }
}

/// Categories `obj`, or the column of `coords` it names.
pub(crate) fn categories(coords: &Bound<PyAny>, obj: &Bound<PyAny>) -> PyResult<Vec<usize>> {
    let obj = args::column(Some(coords), obj, "categories")?;
    obj.py()
        .import("numpy")?
        .call_method1("asarray", (obj, "int64"))?
        .call_method0("tolist")?
        .extract()
        .map_err(|_| invalid("categories must be non-negative integers"))
}

/// Sequential indicator simulation of categories `0..k`, one indicator
/// variogram per category.
#[derive(Serialize, Deserialize)]
#[pyclass(module = "boitata", name = "SIS")]
pub struct Sis {
    variograms: Vec<CoreVariogram>,
    search: estimation::Search,
    #[serde(skip)]
    data: Option<(Vec<Point>, Vec<usize>)>,
    #[serde(skip)]
    holes: Option<Vec<u32>>,
    /// Local proportions at the data.
    #[serde(skip)]
    local: Option<Vec<Vec<f64>>>,
}

/// `n` rows of `k` local proportions.
fn proportion_rows(obj: &Bound<PyAny>, n: usize, k: usize) -> PyResult<Vec<Vec<f64>>> {
    let rows = rows(obj, "proportions")?;
    same_length(n, rows.len(), "proportions")?;
    for row in &rows {
        if row.len() != k {
            return Err(invalid(format!("proportions must have shape (n, {k})")));
        }
        proportion_row(row)?;
    }
    Ok(rows)
}

#[pymethods]
impl Sis {
    /// Writes arrays as Parquet columns and parameters as JSON in the file
    /// metadata; `from_parquet` reads it back.
    fn to_parquet(&self, path: std::path::PathBuf) -> PyResult<()> {
        crate::persist::to_parquet(<Self as pyo3::PyClass>::NAME, self, &path)
    }

    /// Reads `to_parquet` output; raises InvalidInput on another class's file
    /// or a newer format.
    #[staticmethod]
    fn from_parquet(path: std::path::PathBuf) -> PyResult<Self> {
        crate::persist::from_parquet(<Self as pyo3::PyClass>::NAME, &path)
    }

    fn _state(&self) -> PyResult<(String, Option<crate::persist::Columns>)> {
        crate::persist::state(<Self as pyo3::PyClass>::NAME, self)
    }

    fn _meta(&self) -> PyResult<String> {
        crate::persist::meta(<Self as pyo3::PyClass>::NAME, self)
    }

    #[staticmethod]
    fn _from_state(meta: &str, columns: Option<crate::persist::Columns>) -> PyResult<Self> {
        crate::persist::from_state(<Self as pyo3::PyClass>::NAME, meta, columns)
    }

    #[new]
    fn new(variograms: Vec<Variogram>, search: Search) -> PyResult<Self> {
        Ok(Self {
            variograms: variograms.into_iter().map(|v| v.0).collect(),
            search: search.plain("SIS")?,
            data: None,
            holes: None,
            local: None,
        })
    }

    /// Takes the categories ``0..k`` at `coords`. `holes` tag the samples for
    /// `max_per_hole`; samples sharing a location keep the first, with a
    /// warning naming their holes. Both may name columns of `coords`.
    /// `proportions`, shape ``(n, k)`` (an array or a Table such as
    /// `combine_proportions` returns), are local category proportions at the
    /// samples; `simulate` then needs them at the targets, and krigs each
    /// indicator minus its local proportion by simple kriging, so every node
    /// is drawn towards its own proportions.
    #[pyo3(signature = (coords, categories, *, holes=None, proportions=None))]
    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        coords: &Bound<PyAny>,
        categories: &Bound<PyAny>,
        holes: Option<&Bound<PyAny>>,
        proportions: Option<&Bound<PyAny>>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let cats = self::categories(coords, categories)?;
        let k = slf.variograms.len();
        let local = proportions
            .map(|p| proportion_rows(p, cats.len(), k))
            .transpose()?;
        let holes = resolve(coords, holes, "holes")?;
        let (locs, keep, holes) = located(coords, cats.len(), "categories", holes.as_ref(), None)?;
        let cats = pick(&cats, &keep);
        if cats.iter().any(|&c| c >= k) {
            return Err(invalid("every category needs a variogram"));
        }
        slf.data = Some((locs, cats));
        slf.holes = holes;
        slf.local = local.map(|l| pick(&l, &keep));
        Ok(slf)
    }

    /// Summary of `n` realizations, each seeded from `seed` and its index; the ``(n, targets)``
    /// realizations themselves only when `keep`.
    ///
    /// Parameters
    /// ----------
    /// targets : array_like, PointSet or BlockModel
    /// n : int, default 100
    ///     Number of realizations.
    /// seed : int, default 0
    ///     Base RNG seed; realization ``i`` is seeded from `seed` and ``i``.
    /// keep : bool or sequence of int, default False
    ///     Keep all realizations, or those indices, as an ``(n, targets)``
    ///     array.
    /// anisotropy : LocalAnisotropy, optional
    ///     Orients each node's variograms and search. It runs on the random
    ///     path.
    /// blocks : BlockModel, optional
    ///     Coarser BlockModel: each block takes the category filling most of
    ///     its node volume, ties to the smallest, as in `BlockModel.regularize`;
    ///     blocks as in `SGS.simulate`.
    /// proportions : array_like or Table, optional
    ///     Shape ``(targets, k)`` local category proportions at the targets,
    ///     when `fit` had them at the samples.
    /// clean : int or sequence of int, optional
    ///     Odd window side in nodes, or one per axis. Cleans each realization
    ///     on a regular or masked BlockModel by maximum a-posteriori selection
    ///     (Deutsch 1998): every node takes the category with the largest
    ///     count in the window around it, nearer nodes weighing more, nodes on
    ///     a datum keeping their category and weighing 5 times more, and each
    ///     category scaled by its target proportion (the samples', or the
    ///     local proportions) over its proportion in the realization. It
    ///     removes short-scale noise and pulls proportions toward the target;
    ///     a large window smooths more than the variograms imply.
    /// path : {"shared", "random"}, optional
    ///     "shared", one multigrid path for every realization on a regular or
    ///     masked BlockModel, so each node's neighbors and kriging weights are
    ///     found once for a batch of realizations, or "random", a new random
    ///     path per realization. The default is "shared" where it can run and
    ///     "random" otherwise (points, octant or sector searches, min_holes,
    ///     soft boundaries, `anisotropy`); "shared" raises InvalidInput there.
    /// batch : int, optional
    ///     On a shared path, the number of realizations simulated together, by
    ///     default as many as fit in `memory`.
    /// memory : int or float, optional
    ///     Bytes the run may take, at least 1; default 70 % of the memory
    ///     available now. It bounds the realizations simulated at once; a run
    ///     whose single realization does not fit raises InvalidInput.
    ///     Realizations do not depend on `memory` or `batch`.
    ///
    /// Returns
    /// -------
    /// CategoricalSummary
    #[pyo3(signature = (targets, *, n=100, seed=0, keep=None, anisotropy=None, blocks=None, proportions=None, clean=None, path=None, batch=None, memory=None, device=None))]
    #[allow(clippy::too_many_arguments)]
    fn simulate(
        &self,
        py: Python,
        targets: &Bound<PyAny>,
        n: usize,
        seed: u64,
        keep: Option<&Bound<PyAny>>,
        anisotropy: Option<PyRef<crate::lva::LocalAnisotropy>>,
        blocks: Option<PyRef<PyBlockModel>>,
        proportions: Option<&Bound<PyAny>>,
        clean: Option<&Bound<PyAny>>,
        path: Option<&str>,
        batch: Option<usize>,
        memory: Option<f64>,
        device: Option<&str>,
    ) -> PyResult<CategoricalSummary> {
        let dev = resolve_device(device)?;
        let (locs, cats) = self.data.as_ref().ok_or_else(not_fitted)?;
        let half = clean.map(clean_window).transpose()?;
        let lattice = leveled_lattice(targets, locs.iter().copied());
        let cleaning = match half {
            Some(half) => Some((
                lattice.clone().ok_or_else(|| {
                    invalid("clean needs a regular or masked BlockModel as targets")
                })?,
                half,
            )),
            None => None,
        };
        let unsupported = match &lattice {
            None => Some("targets that are not a regular or masked BlockModel"),
            Some(_) if anisotropy.is_some() => Some("a local anisotropy"),
            Some(_) => simulation::shared_unsupported(std::slice::from_ref(&self.search), false),
        };
        let lattice = match (path, unsupported) {
            (Some("random"), _) | (None, Some(_)) => None,
            (None | Some("shared"), None) => lattice,
            (Some("shared"), Some(why)) => {
                return Err(invalid(format!(
                    "path='shared' does not support {why}; use path='random'"
                )));
            }
            (Some(other), _) => {
                return Err(invalid(format!(
                    "path must be 'shared' or 'random', got {other:?}"
                )));
            }
        };
        let grid = crate::estimation::leveled(targets, locs.iter().copied())?;
        let k = self.variograms.len();
        let at_grid = match (&self.local, proportions) {
            (Some(_), Some(p)) => Some(proportion_rows(p, grid.len(), k)?),
            (None, None) => None,
            _ => {
                return Err(invalid(
                    "give local proportions at both fit and simulate, or at neither",
                ));
            }
        };
        let local = self.local.as_deref().zip(at_grid.as_deref());
        let anisotropy = anisotropy.map(|a| a.at_targets(&grid));
        let mut shares = vec![0.0; k];
        for &c in cats {
            shares[c] += 1.0;
        }
        let tidy = |r: Vec<usize>| -> simulation::Result<Vec<usize>> {
            match &cleaning {
                Some((lattice, half)) => simulation::clean::maps(
                    lattice,
                    &r,
                    k,
                    *half,
                    &shares,
                    at_grid.as_deref(),
                    locs,
                    5.0,
                ),
                None => Ok(r),
            }
        };
        let support = support(targets, &grid, blocks)?;
        let keep = keep_arg(keep)?;
        let rows = support.as_ref().map_or(grid.len(), BlockSupport::len);
        let budget = memory_budget(py, memory)?;
        let gpu_why = match &lattice {
            None => Some(
                "random-path simulation (requires regular or masked BlockModel with shared path)",
            ),
            Some(_) => simulation::gpu::sis_gpu_unsupported(
                std::slice::from_ref(&self.search),
                k,
                anisotropy.is_some(),
                support.is_some(),
                cleaning.is_some(),
            ),
        };
        let use_gpu = match dev {
            simulation::Device::Cpu => false,
            simulation::Device::Gpu => {
                if let Some(why) = gpu_why {
                    return Err(invalid(format!(
                        "device='gpu' does not yet support {why} for SIS; use device='cpu' or 'auto'"
                    )));
                }
                true
            }
            simulation::Device::Auto => gpu_why.is_none() && simulation::gpu_available(),
        };
        if let Some(lattice) = lattice {
            let shared = simulation::SharedSgs {
                lattice: &lattice,
                search: std::slice::from_ref(&self.search),
                levels: None,
                seed,
            };
            if use_gpu {
                let gpu_mem = memory.map(|m| m as u64).unwrap_or(0);
                return py
                    .detach(|| {
                        simulation::sis_shared_gpu_summary(
                            locs,
                            cats,
                            self.holes.as_deref(),
                            k,
                            &self.variograms,
                            local,
                            &shared,
                            n,
                            &keep,
                            gpu_mem,
                        )
                    })
                    .map(CategoricalSummary)
                    .map_err(err);
            }
            let size = simulation::in_flight(
                simulation::categorical_bytes(rows, n, k, &keep),
                grid.len() as u64 * 9 + 8 * rows as u64,
                budget,
                n,
            )
            .map_err(err)?;
            return py
                .detach(|| {
                    simulation::categorical_in_batches(
                        n,
                        k,
                        &keep,
                        batch.map_or(size, |b| b.max(1)),
                        |range| {
                            simulation::sis_shared(
                                locs,
                                cats,
                                self.holes.as_deref(),
                                k,
                                &self.variograms,
                                local,
                                &shared,
                                range,
                            )
                        },
                        |b, i| tidy(b.realization(i)).and_then(|r| majority(&support, r, k)),
                    )
                })
                .map(CategoricalSummary)
                .map_err(err);
        }
        let in_flight = simulation::in_flight(
            simulation::categorical_bytes(rows, n, k, &keep),
            grid.len() as u64 * (sequential_node_bytes(1) + 16 * k as u64) + 8 * rows as u64,
            budget,
            n,
        )
        .map_err(err)?;
        py.detach(|| {
            simulation::categorical_bounded(n, k, &keep, in_flight, |i| {
                let params = SisParams {
                    search: self.search.clone(),
                    seed: boitata_core::rng::realization_seed(seed, i as u64),
                };
                let holes = self.holes.as_deref();
                simulation::sis(
                    locs,
                    cats,
                    holes,
                    &grid,
                    k,
                    &self.variograms,
                    &params,
                    local,
                    anisotropy.as_ref(),
                )
                .and_then(|r| tidy(r.categories))
                .and_then(|r| majority(&support, r, k))
            })
        })
        .map(CategoricalSummary)
        .map_err(err)
    }
}

/// The half-widths of a MAPS window given as an odd side in nodes, one for
/// every axis or one per axis.
fn clean_window(window: &Bound<PyAny>) -> PyResult<[usize; 3]> {
    let sides: Vec<usize> = match window.extract::<usize>() {
        Ok(side) => vec![side; 3],
        Err(_) => window.extract()?,
    };
    match sides.as_slice() {
        [x, y] | [x, y, _] if sides.iter().all(|s| s % 2 == 1) => Ok([
            (x - 1) / 2,
            (y - 1) / 2,
            sides.get(2).map_or(0, |z| (z - 1) / 2),
        ]),
        _ => Err(invalid(
            "clean is an odd window side in nodes, or two or three of them",
        )),
    }
}

/// Plurigaussian simulation: facies from thresholding independent latent
/// Gaussian fields through a truncation rule.
///
/// Parameters
/// ----------
/// variograms : Variogram or sequence of Variogram
///     Unit-sill variogram of each latent field, in field order.
/// proportions : sequence of float, optional
///     Facies proportions. Alone, facies ``0..k`` are ordered along the first
///     field, so each touches only its neighbors in that order.
/// rule : int or tuple, optional
///     Hierarchical rule, with `proportions`: a facies, or ``(field,
///     [child, ...])``, which cuts `field` into one slice per child, in
///     order, sized by the proportions of the facies below it. Facies under
///     different children touch only across that cut; for instance
///     ``(0, [4, (1, [0, 1, 2, 3])])`` sets facies 4 apart on the first field
///     and orders the other four on the second.
/// regions : sequence of (bounds, int), optional
///     Explicit rule instead of `proportions`: boxes ``([(low, high), ...],
///     facies)`` of the fields' Gaussian values, one ``(low, high]`` per
///     field, unbounded past the last.
#[derive(Serialize, Deserialize)]
#[pyclass(module = "boitata", name = "Plurigaussian")]
pub struct Plurigaussian {
    variograms: Vec<CoreVariogram>,
    rule: TruncationRule,
    hierarchy: Option<Hierarchy>,
    #[serde(skip)]
    data: Option<(Vec<Point>, Vec<usize>)>,
    /// Local proportions at the data.
    #[serde(skip)]
    local: Option<Vec<Vec<f64>>>,
}

impl Plurigaussian {
    fn facies(&self) -> usize {
        self.rule
            .regions
            .iter()
            .map(|r| r.facies + 1)
            .max()
            .unwrap_or(1)
    }

    /// Local proportions of `n` sites, one row each, for a rule built from
    /// proportions.
    fn local_rows(&self, obj: &Bound<PyAny>, n: usize) -> PyResult<Vec<Vec<f64>>> {
        if self.hierarchy.is_none() {
            return Err(invalid(
                "local proportions need a rule built from proportions",
            ));
        }
        proportion_rows(obj, n, self.facies())
    }
}

fn proportion_row(p: &[f64]) -> PyResult<()> {
    if p.is_empty() || p.iter().any(|&q| !q.is_finite() || q < 0.0) {
        return Err(invalid("proportions must be finite and non-negative"));
    }
    if p.iter().sum::<f64>() <= 0.0 {
        return Err(invalid("proportions must not all be zero"));
    }
    Ok(())
}

fn hierarchy(obj: &Bound<PyAny>) -> PyResult<Hierarchy> {
    if let Ok(facies) = obj.extract::<usize>() {
        return Ok(Hierarchy::Facies(facies));
    }
    let (field, children): (usize, Vec<Bound<PyAny>>) = obj
        .extract()
        .map_err(|_| invalid("rule entries are facies or (field, [children])"))?;
    Ok(Hierarchy::Split {
        field,
        children: children.iter().map(hierarchy).collect::<PyResult<_>>()?,
    })
}

#[pymethods]
impl Plurigaussian {
    /// Writes arrays as Parquet columns and parameters as JSON in the file
    /// metadata; `from_parquet` reads it back.
    fn to_parquet(&self, path: std::path::PathBuf) -> PyResult<()> {
        crate::persist::to_parquet(<Self as pyo3::PyClass>::NAME, self, &path)
    }

    /// Reads `to_parquet` output; raises InvalidInput on another class's file
    /// or a newer format.
    #[staticmethod]
    fn from_parquet(path: std::path::PathBuf) -> PyResult<Self> {
        crate::persist::from_parquet(<Self as pyo3::PyClass>::NAME, &path)
    }

    fn _state(&self) -> PyResult<(String, Option<crate::persist::Columns>)> {
        crate::persist::state(<Self as pyo3::PyClass>::NAME, self)
    }

    fn _meta(&self) -> PyResult<String> {
        crate::persist::meta(<Self as pyo3::PyClass>::NAME, self)
    }

    #[staticmethod]
    fn _from_state(meta: &str, columns: Option<crate::persist::Columns>) -> PyResult<Self> {
        crate::persist::from_state(<Self as pyo3::PyClass>::NAME, meta, columns)
    }

    #[new]
    #[pyo3(signature = (variograms, *, proportions=None, rule=None, regions=None))]
    fn new(
        variograms: &Bound<PyAny>,
        proportions: Option<Vec<f64>>,
        rule: Option<&Bound<PyAny>>,
        regions: Option<Vec<(Vec<(f64, f64)>, usize)>>,
    ) -> PyResult<Self> {
        let variograms: Vec<CoreVariogram> = match variograms.extract::<Variogram>() {
            Ok(v) => vec![v.0],
            Err(_) => variograms
                .extract::<Vec<Variogram>>()?
                .into_iter()
                .map(|v| v.0)
                .collect(),
        };
        if variograms.is_empty() {
            return Err(invalid("give at least one variogram"));
        }
        let fields = variograms.len();
        let mut tree = None;
        let rule = match (proportions, rule, regions) {
            (Some(p), rule, None) => {
                proportion_row(&p)?;
                let hierarchy = match rule {
                    Some(r) => hierarchy(r)?,
                    None => Hierarchy::Split {
                        field: 0,
                        children: (0..p.len()).map(Hierarchy::Facies).collect(),
                    },
                };
                hierarchy.validate(p.len(), fields).map_err(err)?;
                tree.insert(hierarchy).rule(&p)
            }
            (None, None, Some(r)) => TruncationRule {
                regions: r
                    .into_iter()
                    .map(|(bounds, facies)| Region { bounds, facies })
                    .collect(),
            },
            _ => {
                return Err(invalid(
                    "give proportions, with an optional rule, or regions",
                ));
            }
        };
        if rule.regions.is_empty() {
            return Err(invalid("the rule has no regions"));
        }
        if rule.fields() > fields {
            return Err(invalid(format!(
                "the rule thresholds {} fields but {fields} variograms were given",
                rule.fields()
            )));
        }
        Ok(Self {
            variograms,
            rule,
            hierarchy: tree,
            data: None,
            local: None,
        })
    }

    /// The latent fields' variograms.
    #[getter]
    fn variograms(&self) -> Vec<Variogram> {
        self.variograms
            .iter()
            .map(|v| Variogram(v.clone(), Default::default()))
            .collect()
    }

    /// Rescales the ranges of each latent variogram, keeping its structures
    /// and anisotropy, so the indicator semivariograms the rule implies match
    /// the experimental ones.
    ///
    /// Parameters
    /// ----------
    /// experimental : sequence of ExperimentalVariogram or None
    ///     Omnidirectional semivariogram of each facies' indicator, in facies
    ///     order, not standardized; None skips a facies. Lags are weighted by
    ///     their pair counts.
    ///
    /// Returns
    /// -------
    /// Plurigaussian
    ///     This simulator, with the fitted variograms.
    fn fit_variograms<'py>(
        mut slf: PyRefMut<'py, Self>,
        experimental: Vec<Option<PyRef<crate::variogram::ExperimentalVariogram>>>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        if experimental.len() != slf.facies() {
            return Err(invalid(format!(
                "give one experimental variogram per facies ({})",
                slf.facies()
            )));
        }
        let refs: Vec<Option<&variogram::Experimental>> = experimental
            .iter()
            .map(|e| e.as_ref().map(|e| &e.0))
            .collect();
        slf.variograms = simulation::fit_latent(&slf.rule, &slf.variograms, &refs).map_err(err)?;
        Ok(slf)
    }

    /// Indicator semivariogram of each facies the rule and the latent
    /// variograms imply, along the variograms' major axes.
    ///
    /// Parameters
    /// ----------
    /// lags : array_like, shape (m,)
    ///
    /// Returns
    /// -------
    /// ndarray, shape (k, m)
    fn indicator_variograms<'py>(
        &self,
        py: Python<'py>,
        lags: &Bound<PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let lags = finite(lags, "lags")?;
        let k = self.facies();
        let columns: Vec<Vec<f64>> = lags
            .iter()
            .map(|&h| {
                let rho: Vec<f64> = self
                    .variograms
                    .iter()
                    .map(|v| v.cov(h.abs()) / v.total_sill())
                    .collect();
                self.rule.indicator_gammas(&rho, k)
            })
            .collect();
        let rows: Vec<Vec<f64>> = (0..k)
            .map(|f| columns.iter().map(|c| c[f]).collect())
            .collect();
        Ok(matrix(py, &rows, lags.len()))
    }

    /// Takes the conditioning data.
    ///
    /// Parameters
    /// ----------
    /// coords : array_like, shape (n, 2) or (n, 3), PointSet or BlockModel
    /// categories : array_like, shape (n,), or str
    ///     Facies ``0..k`` of each sample, or the column of `coords` holding
    ///     them.
    /// holes : array_like or str, optional
    ///     Drill-hole ids or names; samples sharing a location keep the first.
    /// proportions : array_like, shape (n, k), optional
    ///     Local facies proportions at the samples, for a rule built from
    ///     proportions; `simulate` then needs them at the targets.
    #[pyo3(signature = (coords, categories, *, holes=None, proportions=None))]
    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        coords: &Bound<PyAny>,
        categories: &Bound<PyAny>,
        holes: Option<&Bound<PyAny>>,
        proportions: Option<&Bound<PyAny>>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let facies = self::categories(coords, categories)?;
        let local = proportions
            .map(|p| slf.local_rows(p, facies.len()))
            .transpose()?;
        let holes = resolve(coords, holes, "holes")?;
        let (locs, keep, _) = located(coords, facies.len(), "categories", holes.as_ref(), None)?;
        slf.local = local.map(|l| pick(&l, &keep));
        slf.data = Some((locs, pick(&facies, &keep)));
        Ok(slf)
    }

    /// Summary of `n` realizations; same options as `SIS.simulate`, `memory`
    /// included, and `proportions` of shape ``(targets, k)``, the local facies
    /// proportions at the targets, when `fit` had them at the samples.
    ///
    /// Without `anisotropy`, each latent field is a turning-bands simulation
    /// conditioned on a Gibbs sample at the data. With `anisotropy`, the Gibbs
    /// covariance between data `i` and `j` is the average of the covariances
    /// in the anisotropy at `i` and at `j`. The average is symmetric. It is
    /// the covariance locally varying anisotropy kriging uses for a pair that
    /// shares one anisotropy, and here each datum is read in the anisotropy
    /// of its nearest node. Each field is then a sequential Gaussian
    /// simulation: the search and the simple kriging at a node use that
    /// node's anisotropy. An anisotropy that repeats the variograms'
    /// anisotropy at every node leaves the Gibbs covariance unchanged. The
    /// field is still sequential, so it differs from turning bands.
    ///
    /// Parameters
    /// ----------
    /// targets : array_like, PointSet or BlockModel
    /// n : int, default 100
    ///     Number of realizations.
    /// seed : int, default 0
    /// keep : bool or sequence of int, default False
    ///     Keep all realizations, or those indices.
    /// anisotropy : LocalAnisotropy, optional
    ///     Orientation of each target. A field given on other locations is
    ///     transferred by nearest neighbor.
    /// blocks : BlockModel, optional
    ///     Coarser blocks each realization is summarized at, as in
    ///     `SIS.simulate`.
    /// proportions : array_like, shape (targets, k), optional
    ///     Local facies proportions at the targets, when `fit` had them at
    ///     the samples.
    /// memory : int or float, optional
    ///     Bytes the run may take. The realizations do not depend on it.
    ///
    /// Returns
    /// -------
    /// CategoricalSummary
    #[pyo3(signature = (targets, *, n=100, seed=0, keep=None, anisotropy=None, blocks=None, proportions=None, memory=None, device=None))]
    #[allow(clippy::too_many_arguments)]
    fn simulate(
        &self,
        py: Python,
        targets: &Bound<PyAny>,
        n: usize,
        seed: u64,
        keep: Option<&Bound<PyAny>>,
        anisotropy: Option<PyRef<crate::lva::LocalAnisotropy>>,
        blocks: Option<PyRef<PyBlockModel>>,
        proportions: Option<&Bound<PyAny>>,
        memory: Option<f64>,
        device: Option<&str>,
    ) -> PyResult<CategoricalSummary> {
        let dev = resolve_device(device)?;
        let (locs, facies) = self.data.as_ref().ok_or_else(not_fitted)?;
        let grid = crate::estimation::leveled(targets, locs.iter().copied())?;
        let local = match (&self.local, proportions) {
            (Some(at_data), Some(p)) => Some((at_data, self.local_rows(p, grid.len())?)),
            (None, None) => None,
            _ => {
                return Err(invalid(
                    "give local proportions at both fit and simulate, or at neither",
                ));
            }
        };
        let support = support(targets, &grid, blocks)?;
        let k = self.facies();
        let keep = keep_arg(keep)?;
        let gpu_why = simulation::gpu::pgs_gpu_unsupported(
            &self.variograms,
            k,
            &self.rule,
            facies,
            false,
            anisotropy.is_some(),
            local.is_some(),
            support.is_some(),
        );
        let use_gpu = match dev {
            simulation::Device::Cpu => false,
            simulation::Device::Gpu => {
                if let Some(why) = gpu_why {
                    return Err(invalid(format!(
                        "device='gpu' does not yet support {why} for Plurigaussian; use device='cpu' or 'auto'"
                    )));
                }
                true
            }
            simulation::Device::Auto => gpu_why.is_none() && simulation::gpu_available(),
        };
        if use_gpu {
            let gpu_mem = gpu_memory_budget(memory)?;
            let params = PgsParams {
                seed,
                ..Default::default()
            };
            return py
                .detach(|| {
                    simulation::pgs_gpu_summary(
                        locs,
                        facies,
                        &grid,
                        &self.variograms,
                        &self.rule,
                        k,
                        &params,
                        n,
                        &keep,
                        gpu_mem,
                    )
                })
                .map(CategoricalSummary)
                .map_err(err);
        }
        let rows = support.as_ref().map_or(grid.len(), BlockSupport::len);
        let latent = self.variograms.len() as u64;
        let in_flight = simulation::in_flight(
            simulation::categorical_bytes(rows, n, k, &keep),
            grid.len() as u64 * (sequential_node_bytes(1) + 16 * latent) + 8 * rows as u64,
            memory_budget(py, memory)?,
            n,
        )
        .map_err(err)?;
        let anisotropy = anisotropy.map(|a| a.at_targets(&grid));
        py.detach(|| {
            let bands = TurningBandsParams::default();
            let prepared = match &anisotropy {
                Some(local) => simulation::pgs::LatentFields::with_anisotropy(
                    locs,
                    &grid,
                    &self.variograms,
                    &bands,
                    local,
                )?,
                None => simulation::pgs::LatentFields::new(locs, &grid, &self.variograms, &bands)?,
            };
            let rule = &self.rule;
            simulation::categorical_bounded(n, k, &keep, in_flight, |i| {
                let params = PgsParams {
                    seed: boitata_core::rng::realization_seed(seed, i as u64),
                    ..Default::default()
                };
                match (&local, &self.hierarchy) {
                    (Some((at_data, at_grid)), Some(tree)) => {
                        prepared.categories_local(facies, &grid, tree, at_data, at_grid, &params)
                    }
                    _ => prepared.categories(facies, &grid, rule, &params),
                }
                .and_then(|f| majority(&support, f, k))
            })
        })
        .map(CategoricalSummary)
        .map_err(err)
    }
}

/// One Gaussian draw at `coords` honoring `bounds` (`(n, 2)` lower/upper).
#[pyfunction]
#[pyo3(signature = (coords, bounds, variogram, *, iterations=200, burn_in=50, seed=0))]
fn gibbs<'py>(
    py: Python<'py>,
    coords: &Bound<PyAny>,
    bounds: &Bound<PyAny>,
    variogram: Variogram,
    iterations: usize,
    burn_in: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyAny>> {
    let locs = points(coords)?;
    let bounds: Vec<(f64, f64)> = rows(bounds, "bounds")?
        .into_iter()
        .map(|r| match r[..] {
            [lo, hi] => Ok((lo, hi)),
            _ => Err(invalid("bounds must have shape (n, 2)")),
        })
        .collect::<PyResult<_>>()?;
    same_length(locs.len(), bounds.len(), "bounds")?;
    let params = GibbsParams {
        iterations,
        burn_in,
        seed,
    };
    let out = simulation::gibbs(&locs, &bounds, &variogram.0, &params).map_err(err)?;
    Ok(array1(py, out).into_any())
}

/// Localized grades of selective blocks from their simulated realizations.
///
/// Each panel pools the ``n`` realizations of the blocks it holds, sorts the
/// pooled values, and gives its block ranked ``i`` the mean of the ``i``-th
/// chunk of ``n`` sorted values. The blocks average to the pooled mean and
/// reproduce the pooled grade-tonnage curve at tonnages ``k / blocks``,
/// without a change-of-support model. Partial panels localize over the blocks
/// present.
///
/// Parameters
/// ----------
/// smus : BlockModel
///     Selective blocks nesting in the panels: same rotation, sizes dividing
///     the panel sizes, grids aligned; not sub-blocked.
/// ranking : str
///     Column of `smus` ordering the blocks within a panel, such as a direct
///     kriging or the E-type mean of the realizations; ties follow row order.
/// panels : BlockModel
/// realizations : array_like
///     ``(n, len(smus))`` realizations at selective-block support, as from
///     ``simulate(..., blocks=smus, keep=True).realizations``.
/// name : str, default "localized"
///     Name of the new column.
///
/// Returns
/// -------
/// BlockModel
///     `smus` with the localized grades; null outside every panel.
///
/// Raises
/// ------
/// InvalidInput
///     If the blocks do not nest, a block inside a panel has a null rank, or
///     the realizations are not finite.
#[pyfunction]
#[pyo3(signature = (smus, ranking, panels, realizations, *, name="localized"))]
fn localize(
    py: Python,
    smus: PyRef<PyBlockModel>,
    ranking: &str,
    panels: PyRef<PyBlockModel>,
    realizations: &Bound<PyAny>,
    name: &str,
) -> PyResult<PyBlockModel> {
    let rank = crate::transforms::nullable(&smus, ranking)?;
    let reals = rows(realizations, "realizations")?;
    let (panel_model, smu_model) = (&panels.0, &smus.0);
    let out = py
        .detach(|| simulation::localize(panel_model, smu_model, &rank, &reals))
        .map_err(err)?;
    let column: arrow_array::Float64Array = out.into_iter().collect();
    Ok(PyBlockModel(
        smus.0
            .with_column(name, std::sync::Arc::new(column))
            .map_err(invalid)?,
    ))
}

/// A size or angle of an object set: a number, or a ``(min, max)`` range.
fn object_param(
    set: &Bound<pyo3::types::PyDict>,
    key: &str,
    default: Option<f64>,
) -> PyResult<Param> {
    let Some(value) = set.get_item(key)? else {
        return default
            .map(Param::Fixed)
            .ok_or_else(|| invalid(format!("an object set needs {key:?}")));
    };
    if let Ok(v) = value.extract::<f64>() {
        return Ok(Param::Fixed(v));
    }
    value
        .extract::<(f64, f64)>()
        .map(|(lo, hi)| Param::Uniform(lo, hi))
        .map_err(|_| invalid(format!("{key} must be a number or a (min, max) pair")))
}

/// An object set from its dict; `flat` for a 2D grid, where thickness and
/// the minor radius are optional.
fn object_set(set: &Bound<pyo3::types::PyDict>, flat: bool) -> PyResult<ObjectSet> {
    let text = |key: &str| -> PyResult<String> {
        set.get_item(key)?
            .ok_or_else(|| invalid(format!("an object set needs {key:?}")))?
            .extract()
            .map_err(|_| invalid(format!("{key} must be a string")))
    };
    let shape = text("shape")?;
    let keys: &[&str] = match shape.as_str() {
        "channel" => &["width", "thickness", "azimuth", "wavelength", "amplitude"],
        "ellipsoid" => &["radii", "azimuth", "dip", "rake"],
        _ => {
            return Err(invalid(format!(
                "shape must be 'channel' or 'ellipsoid', got {shape:?}"
            )));
        }
    };
    for key in set.keys() {
        let key: String = key.extract()?;
        if !["shape", "code", "proportion"].contains(&key.as_str()) && !keys.contains(&key.as_str())
        {
            return Err(invalid(format!(
                "a {shape} set takes code, proportion, {}; not {key:?}",
                keys.join(", ")
            )));
        }
    }
    let code = set
        .get_item("code")?
        .ok_or_else(|| invalid("an object set needs \"code\""))?
        .extract::<u8>()
        .map_err(|_| invalid("code must be an integer 0 to 254"))?;
    let proportion = set
        .get_item("proportion")?
        .ok_or_else(|| invalid("an object set needs \"proportion\""))?
        .extract::<f64>()
        .map_err(|_| invalid("proportion must be a number"))?;
    let unused = flat.then_some(1.0);
    let shape = if shape == "channel" {
        let amplitude = object_param(set, "amplitude", Some(0.0))?;
        let straight = set.get_item("amplitude")?.is_none();
        Shape::Channel {
            width: object_param(set, "width", None)?,
            thickness: object_param(set, "thickness", unused)?,
            azimuth: object_param(set, "azimuth", Some(0.0))?,
            wavelength: object_param(set, "wavelength", straight.then_some(1.0))?,
            amplitude,
        }
    } else {
        let radii = set
            .get_item("radii")?
            .ok_or_else(|| invalid("an ellipsoid set needs \"radii\""))?;
        let radii: Vec<Bound<PyAny>> = radii
            .try_iter()
            .and_then(|r| r.collect())
            .map_err(|_| invalid("radii must be (major, semi-major, minor)"))?;
        let radius = |r: &Bound<PyAny>| -> PyResult<Param> {
            if let Ok(v) = r.extract::<f64>() {
                return Ok(Param::Fixed(v));
            }
            r.extract::<(f64, f64)>()
                .map(|(lo, hi)| Param::Uniform(lo, hi))
                .map_err(|_| invalid("each radius must be a number or a (min, max) pair"))
        };
        let radii = match (&radii[..], flat) {
            ([a, b, c], _) => [radius(a)?, radius(b)?, radius(c)?],
            ([a, b], true) => [radius(a)?, radius(b)?, Param::Fixed(1.0)],
            _ => {
                return Err(invalid(match flat {
                    true => "radii must be (major, semi-major) or (major, semi-major, minor)",
                    false => "radii must be (major, semi-major, minor) on a 3D grid",
                }));
            }
        };
        Shape::Ellipsoid {
            radii,
            azimuth: object_param(set, "azimuth", Some(0.0))?,
            dip: object_param(set, "dip", Some(0.0))?,
            rake: object_param(set, "rake", Some(0.0))?,
        }
    };
    Ok(ObjectSet {
        code,
        proportion,
        shape,
    })
}

/// Categorical training image drawn from channels and ellipsoids.
///
/// The image starts as `background`. Each object set, in order, adds
/// objects of its shape with its code at random places until the code covers
/// its ``proportion`` of the cells. A later set overwrites the cells of the
/// earlier ones, so their final shares can end below their proportions; the
/// last object of a set can overshoot. Objects cut by the edges of the grid
/// are as frequent as whole ones.
///
/// Every size and angle of a set is a number, or a ``(min, max)`` range drawn
/// uniformly for each object. Lengths are in the units of the cell sizes and
/// angles in degrees, in world coordinates: azimuth clockwise from north, dip
/// positive down.
///
/// - ``{"shape": "channel", ...}``: a channel across the whole grid, with a
///   flat top and a lens-shaped cross-section, ``thickness`` deep at its
///   centreline. Keys ``width``, ``thickness`` (optional on a 2D grid),
///   ``azimuth`` (default 0), ``amplitude`` (how far the centreline swings to
///   each side, default 0 for straight channels) and ``wavelength`` (distance
///   between two bends on the same side, needed with ``amplitude``). On a 2D
///   grid, a sinuous band.
/// - ``{"shape": "ellipsoid", ...}``: keys ``radii`` (major, semi-major,
///   minor; the minor radius is optional on a 2D grid), ``azimuth``, ``dip``
///   and ``rake`` of the major axis (default 0). On a 2D grid, an ellipse
///   along ``azimuth``.
///
/// Every set also has ``code``, an integer 0 to 254, and ``proportion``,
/// above 0 and below 1.
///
/// Parameters
/// ----------
/// grid : BlockModel
///     The grid whose geometry the image takes, 2D (one layer) or 3D,
///     optionally rotated.
/// objects : sequence of dict
///     The object sets, in the order they are laid down.
/// background : int, default 0
///     Code of the cells no object covers, 0 to 254.
/// column : str, default "facies"
///     Name of the code column.
/// seed : int, default 0
///     The same seed and objects give the same image on any number of
///     threads.
///
/// Returns
/// -------
/// BlockModel
///     A regular model on the geometry of `grid` with the codes in `column`.
///
/// Raises
/// ------
/// InvalidInput
///     If a set has an unknown shape or key, a size is not positive, a range
///     is reversed, a proportion is outside (0, 1), or a set has not reached
///     its proportion after 100 000 objects.
///
/// Examples
/// --------
/// >>> grid = bt.BlockModel((0, 0, 0), (1, 1, 1), (120, 120, 1))
/// >>> ti = bt.object_training_image(
/// ...     grid,
/// ...     [
/// ...         {"shape": "channel", "code": 1, "proportion": 0.25, "width": 8,
/// ...          "azimuth": (-20, 20), "amplitude": 8, "wavelength": 60},
/// ...         {"shape": "ellipsoid", "code": 2, "proportion": 0.05, "radii": (10, 6)},
/// ...     ],
/// ...     seed=0,
/// ... )
#[pyfunction]
#[pyo3(signature = (grid, objects, *, background=0, column="facies", seed=0))]
fn object_training_image(
    py: Python,
    grid: PyRef<PyBlockModel>,
    objects: Vec<Bound<pyo3::types::PyDict>>,
    background: u8,
    column: &str,
    seed: u64,
) -> PyResult<PyBlockModel> {
    let geometry = *grid.0.geometry();
    let sets = objects
        .iter()
        .map(|set| object_set(set, geometry.count[2] == 1))
        .collect::<PyResult<Vec<_>>>()?;
    let mut model = py
        .detach(|| simulation::object_training_image(geometry, &sets, background, seed, column))
        .map_err(err)?;
    model.crs = grid.0.crs.clone();
    model.length_unit = grid.0.length_unit.clone();
    Ok(PyBlockModel(model))
}

/// Realizations, or an estimate, corrected to a target distribution.
///
/// Each realization's values are ranked and the value ranked ``i`` of ``m``
/// is mapped to the reference quantile at ``(i + 0.5) / m``, then moved
/// `strength` of the way from its original value: at 1 every realization
/// takes the reference histogram exactly, at 0 nothing changes. Ranks are
/// kept, ties in the order of the targets, so the spatial pattern of each
/// realization stays; the correction is exact in distribution only, its
/// variogram moves with the values. Realizations are corrected in parallel,
/// identically on any number of threads.
///
/// Parameters
/// ----------
/// values : SimulationSummary or array_like
///     A summary simulated with ``keep=``, its ``(len(kept), targets)``
///     realizations, or one ``(targets,)`` estimate; NaN stays NaN.
/// reference : array_like, KernelDensity or GaussianMixture
///     Data values, whose weighted distribution is the target (quantiles
///     interpolate between the midpoints of the cumulative weights, NaN
///     dropped), or a fitted one-variable distribution.
/// weights : array_like, optional
///     Declustering weights of the reference data.
/// strength : float
///     Share of the correction applied, in [0, 1].
/// realizations : sequence of int, optional
///     The realizations to correct, e.g. those a `check_realizations` shows
///     outside a tolerance; the others are returned unchanged. Default all.
///
/// Returns
/// -------
/// ndarray
///     The corrected values, shaped as `values` (``(n, targets)`` for a
///     summary).
///
/// Raises
/// ------
/// InvalidInput
///     If a summary holds no realizations, `strength` is outside [0, 1], a
///     realization index is out of range, or the reference is empty.
#[pyfunction]
#[pyo3(signature = (values, reference, *, weights=None, strength=1.0, realizations=None))]
fn correct_distribution<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    reference: &Bound<'py, PyAny>,
    weights: Option<&Bound<'py, PyAny>>,
    strength: f64,
    realizations: Option<Vec<usize>>,
) -> PyResult<Bound<'py, PyAny>> {
    let (rows, single) = if let Ok(s) = values.cast::<SimulationSummary>() {
        let s = s.get();
        if s.0.kept.is_empty() {
            return Err(invalid(
                "the summary holds no realizations; simulate with keep=",
            ));
        }
        (s.0.realizations.clone(), false)
    } else if let Ok(v) = floats(values, "values") {
        (vec![v], true)
    } else {
        (rows(values, "values")?, false)
    };
    let fitted;
    let empirical;
    let target: &dyn transforms::Reference = match crate::transforms::Reference::extract(reference)
    {
        Ok(r) => {
            fitted = r;
            fitted.distribution()
        }
        Err(_) => {
            let data = floats(reference, "reference")?;
            let w = optional_finite(weights, "weights")?;
            if let Some(w) = &w {
                same_length(data.len(), w.len(), "weights")?;
            }
            let keep: Vec<usize> = (0..data.len()).filter(|&i| !data[i].is_nan()).collect();
            let w = w.map(|w| pick(&w, &keep));
            empirical =
                simulation::Empirical::new(&pick(&data, &keep), w.as_deref()).map_err(err)?;
            &empirical
        }
    };
    let out = py
        .detach(|| {
            simulation::correct_distribution(&rows, target, strength, realizations.as_deref())
        })
        .map_err(err)?;
    Ok(match single {
        true => array1(py, out.into_iter().next().expect("one row")).into_any(),
        false => matrix(py, &out, rows.first().map_or(0, Vec::len)).into_any(),
    })
}

/// Representative realizations by k-medoids, e.g. the truths of a drill hole
/// spacing study.
///
/// Realizations are compared by the Euclidean distance between their values
/// (block or panel grades, one column per target). A seeded k-medoids++ start
/// is refined by PAM swaps until no exchange of a medoid for another
/// realization lowers the total distance of every realization to its nearest
/// medoid. Each medoid is a simulated realization standing for its cluster,
/// so a few medoids span the range of outcomes that a random draw of the same
/// size may miss. Distances are computed in parallel, identically on any
/// number of threads.
///
/// Parameters
/// ----------
/// realizations : SimulationSummary or array_like
///     A summary simulated with ``keep=``, or ``(n_realizations, targets)``
///     values. Targets that are not finite in any realization are ignored.
/// n : int
///     Number of realizations to select, 1 to the number of realizations.
/// seed : int
///     Seed of the k-medoids++ start.
///
/// Returns
/// -------
/// ndarray
///     ``(n,)`` row indices of the medoids (positions in ``kept`` for a
///     summary), by cluster size, largest first, ties by index.
///
/// Raises
/// ------
/// InvalidInput
///     If a summary holds no realizations, `n` is out of range, no target
///     is finite in every realization, or the distances overflow.
///
/// Examples
/// --------
/// >>> truths = bt.select_realizations(summary, 5, seed=1)
/// >>> summary.realizations[truths].shape
/// (5, 400)
#[pyfunction]
#[pyo3(signature = (realizations, n, *, seed=0))]
fn select_realizations<'py>(
    py: Python<'py>,
    realizations: &Bound<'py, PyAny>,
    n: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let reals = if let Ok(s) = realizations.cast::<SimulationSummary>() {
        let s = s.get();
        if s.0.kept.is_empty() {
            return Err(invalid(
                "the summary holds no realizations; simulate with keep=",
            ));
        }
        s.0.realizations.clone()
    } else {
        rows(realizations, "realizations")?
    };
    let picked = py
        .detach(|| simulation::select_realizations(&reals, n, seed))
        .map_err(err)?;
    Ok(picked
        .into_iter()
        .map(|i| i as i64)
        .collect::<Vec<_>>()
        .into_pyarray(py))
}

/// The seed of realization `k` of a run seeded with `seed`.
#[pyfunction]
fn _realization_seed(seed: u64, k: u64) -> u64 {
    boitata_core::rng::realization_seed(seed, k)
}

/// Standard-Gaussian field at `coords`, fixed by the box `lo..hi` and `seed`.
#[pyfunction]
#[pyo3(signature = (coords, variogram, lo, hi, *, seed, bands=300))]
fn _gaussian_field<'py>(
    py: Python<'py>,
    coords: &Bound<'py, PyAny>,
    variogram: Variogram,
    lo: [f64; 3],
    hi: [f64; 3],
    seed: u64,
    bands: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let locs = points(coords)?;
    let field = py
        .detach(|| {
            simulation::turning_bands::gaussian_field(&locs, lo, hi, &variogram.0, bands, seed)
        })
        .map_err(err)?;
    Ok(array1(py, field))
}

/// `realizations` at `targets`, one per row, averaged to the summary rows of
/// `blocks`, `window` or `groups` as `simulate` does, and the `groups` labels.
#[pyfunction]
#[pyo3(signature = (targets, realizations, *, blocks=None, window=None, groups=None))]
#[allow(clippy::type_complexity)]
fn _summary_rows<'py>(
    py: Python<'py>,
    targets: &Bound<'py, PyAny>,
    realizations: numpy::PyReadonlyArray2<f64>,
    blocks: Option<PyRef<PyBlockModel>>,
    window: Option<Vec<f64>>,
    groups: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Option<Vec<Bound<'py, PyAny>>>)> {
    let grid = self::targets(targets)?;
    let realizations = realizations.as_array();
    same_length(grid.len(), realizations.ncols(), "realizations")?;
    let (rows, _) = summary_rows(
        py,
        targets,
        &grid,
        grid.len(),
        blocks,
        window,
        groups,
        None,
        None,
        None,
        None,
    )?;
    let averaged = realizations
        .rows()
        .into_iter()
        .map(|r| rows.of(r.to_vec()))
        .collect::<simulation::Result<Vec<_>>>()
        .map_err(err)?;
    let width = averaged.first().map_or(0, Vec::len);
    let labels = rows
        .labels
        .as_ref()
        .map(|g| {
            g.iter()
                .map(|l| crate::estimation::py_label(py, l))
                .collect()
        })
        .transpose()?;
    Ok((matrix(py, &averaged, width), labels))
}

fn data_columns(d: &Data) -> Columns {
    let mut columns = persist::point_columns(d.locs.iter().copied());
    columns.push(persist::column("value", d.values.iter().copied()));
    let weights = (0..d.values.len())
        .map(|i| d.weights.as_ref().map(|w| w[i]))
        .collect();
    columns.push(("weight".into(), weights));
    columns.push(hole_column(d.holes.as_deref(), d.values.len()));
    if let Some(trend) = &d.trend {
        columns.push(persist::column("trend", trend.iter().copied()));
    }
    if let Some(domains) = &d.domains {
        columns.push(persist::column(
            "domain",
            domains.iter().map(|&c| f64::from(c)),
        ));
    }
    if let Some(secondary) = &d.secondary {
        columns.push(persist::column("secondary", secondary.iter().copied()));
    }
    columns
}

fn hole_column(holes: Option<&[u32]>, n: usize) -> (String, Vec<Option<f64>>) {
    let holes = (0..n).map(|i| holes.map(|h| f64::from(h[i]))).collect();
    ("hole".into(), holes)
}

/// Hole codes, or `None` when the column is missing (files written before
/// holes were kept) or null.
fn holes_from(found: &Found, n: usize) -> PyResult<Option<Vec<u32>>> {
    let Ok(holes) = found.optional("hole") else {
        return Ok(None);
    };
    same_length(n, holes.len(), "hole")?;
    let holes: Option<Vec<f64>> = holes.into_iter().collect();
    holes
        .map(|h| {
            h.into_iter()
                .map(|v| Ok(persist::index(v)? as u32))
                .collect()
        })
        .transpose()
}

/// The data of `found`, whose domain codes must index the `fitted` labels.
fn data_from(found: &Found, classes: Option<usize>, fitted: Option<&[Label]>) -> PyResult<Data> {
    let (locs, values, weights) = (
        found.points()?,
        found.values("value")?,
        found.optional("weight")?,
    );
    same_length(locs.len(), values.len(), "value")?;
    let weights: Option<Vec<f64>> = weights.into_iter().collect();
    let trend = found
        .optional("trend")
        .ok()
        .map(|_| found.values("trend"))
        .transpose()?;
    let secondary = found
        .optional("secondary")
        .ok()
        .map(|_| found.values("secondary"))
        .transpose()?;
    let domains = found
        .optional("domain")
        .ok()
        .map(|_| found.indices("domain"))
        .transpose()?;
    if let Some(d) = &domains {
        same_length(locs.len(), d.len(), "domain")?;
    }
    let known = fitted.map_or(0, <[Label]>::len);
    match &domains {
        Some(d) if d.iter().any(|&c| c >= known) => {
            return Err(invalid("domain codes need their labels"));
        }
        None if known > 0 => return Err(invalid("domain labels need a domain column")),
        _ => {}
    }
    let data = Data {
        holes: holes_from(found, locs.len())?,
        locs,
        values,
        weights,
        trend,
        domains: domains.map(|d| d.into_iter().map(|c| c as u32).collect()),
        secondary,
    };
    data.check(classes)?;
    Ok(data)
}

fn category_columns((locs, categories): &(Vec<Point>, Vec<usize>)) -> Columns {
    let mut columns = persist::point_columns(locs.iter().copied());
    let categories = categories.iter().map(|&c| c as f64);
    columns.push(persist::column("category", categories));
    columns
}

fn categories_from(found: &Found, k: usize) -> PyResult<(Vec<Point>, Vec<usize>)> {
    let (locs, categories) = (found.points()?, found.indices("category")?);
    same_length(locs.len(), categories.len(), "category")?;
    if categories.iter().any(|&c| c >= k) {
        return Err(invalid("category out of range"));
    }
    Ok((locs, categories))
}

impl Tabular for Sgs {
    fn rows(&self) -> Option<usize> {
        self.data.as_ref().map(|d| d.values.len())
    }

    fn columns(&self) -> Option<Columns> {
        self.data.as_ref().map(data_columns)
    }

    fn restore(&mut self, columns: Found) -> PyResult<()> {
        self.data = Some(data_from(
            &columns,
            Some(self.classes),
            self.domains.as_deref(),
        )?);
        Ok(())
    }
}

impl Tabular for Dss {
    fn rows(&self) -> Option<usize> {
        self.data.as_ref().map(|d| d.values.len())
    }

    fn columns(&self) -> Option<Columns> {
        self.data.as_ref().map(data_columns)
    }

    fn restore(&mut self, columns: Found) -> PyResult<()> {
        self.data = Some(data_from(&columns, None, self.domains.as_deref())?);
        Ok(())
    }
}

impl Tabular for TurningBands {
    fn rows(&self) -> Option<usize> {
        self.data.as_ref().map(|d| d.values.len())
    }

    fn columns(&self) -> Option<Columns> {
        self.data.as_ref().map(data_columns)
    }

    fn restore(&mut self, columns: Found) -> PyResult<()> {
        self.data = Some(data_from(
            &columns,
            Some(self.classes),
            self.domains.as_deref(),
        )?);
        Ok(())
    }
}

impl Tabular for Sis {
    fn rows(&self) -> Option<usize> {
        self.data.as_ref().map(|d| d.0.len())
    }

    fn columns(&self) -> Option<Columns> {
        self.data.as_ref().map(|d| {
            let mut columns = category_columns(d);
            columns.push(hole_column(self.holes.as_deref(), d.0.len()));
            columns
        })
    }

    fn restore(&mut self, columns: Found) -> PyResult<()> {
        let data = categories_from(&columns, self.variograms.len())?;
        self.holes = holes_from(&columns, data.0.len())?;
        self.data = Some(data);
        Ok(())
    }
}

impl Tabular for Plurigaussian {
    fn columns(&self) -> Option<Columns> {
        self.data.as_ref().map(|d| {
            let mut columns = category_columns(d);
            if let Some(local) = &self.local {
                for j in 0..self.facies() {
                    let name = format!("proportion_{j}");
                    columns.push(persist::column(&name, local.iter().map(|row| row[j])));
                }
            }
            columns
        })
    }

    fn restore(&mut self, columns: Found) -> PyResult<()> {
        let data = categories_from(&columns, self.facies())?;
        if columns.values("proportion_0").is_ok() {
            let k = self.facies();
            let cols = (0..k)
                .map(|j| columns.values(&format!("proportion_{j}")))
                .collect::<PyResult<Vec<_>>>()?;
            for c in &cols {
                same_length(data.0.len(), c.len(), "proportions")?;
            }
            self.local = Some(
                (0..data.0.len())
                    .map(|i| cols.iter().map(|c| c[i]).collect())
                    .collect(),
            );
        }
        self.data = Some(data);
        Ok(())
    }
}

/// The per-realization part of a summary; per-target arrays are columns.
#[derive(Serialize, Deserialize)]
struct ContinuousMeta {
    n: usize,
    #[serde(with = "boitata_core::nonfinite")]
    cutoffs: Vec<f64>,
    #[serde(with = "boitata_core::nonfinite")]
    quantiles: Vec<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    tolerances: Vec<f64>,
    #[serde(with = "boitata_core::nonfinite")]
    realization_mean: Vec<f64>,
    #[serde(with = "boitata_core::nonfinite")]
    realization_above: Vec<Vec<f64>>,
    kept: Vec<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    grade_tonnage: Option<TonnageMeta>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    groups: Option<Vec<args::Label>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    unit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tonnes: Option<String>,
}

/// [`simulation::post::RealizedTonnage`] in the file metadata.
#[derive(Serialize, Deserialize)]
struct TonnageMeta {
    cutoffs: Vec<f64>,
    groups: Vec<Option<u32>>,
    names: Vec<String>,
    tonnage: Vec<Vec<Vec<f64>>>,
    metal: Vec<Vec<Vec<f64>>>,
}

impl Serialize for SimulationSummary {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let c = &self.0;
        ContinuousMeta {
            n: c.n,
            cutoffs: c.cutoffs.clone(),
            quantiles: c.quantiles.clone(),
            tolerances: c.tolerances.clone(),
            realization_mean: c.realization_mean.clone(),
            realization_above: c.realization_above.clone(),
            kept: c.kept.clone(),
            grade_tonnage: c.grade_tonnage.as_ref().map(|t| TonnageMeta {
                cutoffs: t.cutoffs.clone(),
                groups: t.groups.clone(),
                names: t.names.clone(),
                tonnage: t.tonnage.clone(),
                metal: t.metal.clone(),
            }),
            groups: self.1.clone(),
            unit: self.2.clone(),
            tonnes: self.3.clone(),
        }
        .serialize(s)
    }
}

impl<'de> Deserialize<'de> for SimulationSummary {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let m = ContinuousMeta::deserialize(d)?;
        if m.realization_mean.len() != m.n
            || m.realization_above.len() != m.cutoffs.len()
            || m.realization_above.iter().any(|r| r.len() != m.n)
        {
            return Err(serde::de::Error::custom(
                "per-realization arrays need n values",
            ));
        }
        Ok(Self(
            ContinuousSummary {
                n: m.n,
                mean: vec![],
                variance: vec![],
                cutoffs: m.cutoffs,
                probability_above: vec![],
                mean_above: vec![],
                quantiles: m.quantiles,
                quantile_values: vec![],
                tolerances: m.tolerances,
                precision: vec![],
                realization_mean: m.realization_mean,
                realization_above: m.realization_above,
                kept: m.kept,
                realizations: vec![],
                grade_tonnage: m.grade_tonnage.map(|t| simulation::post::RealizedTonnage {
                    cutoffs: t.cutoffs,
                    groups: t.groups,
                    names: t.names,
                    tonnage: t.tonnage,
                    metal: t.metal,
                }),
            },
            m.groups,
            m.unit,
            m.tonnes,
        ))
    }
}

impl Tabular for SimulationSummary {
    fn columns(&self) -> Option<Columns> {
        let c = &self.0;
        let column = |name: String, v: &Vec<f64>| persist::column(&name, v.iter().copied());
        let mut out = vec![
            column("mean".into(), &c.mean),
            column("variance".into(), &c.variance),
        ];
        for (i, cut) in c.cutoffs.iter().enumerate() {
            out.push(column(format!("p_above_{cut}"), &c.probability_above[i]));
            out.push(column(format!("mean_above_{cut}"), &c.mean_above[i]));
        }
        for (q, values) in c.quantiles.iter().zip(&c.quantile_values) {
            out.push(column(format!("q{q}"), values));
        }
        for (r, values) in c.tolerances.iter().zip(&c.precision) {
            out.push(column(format!("precision_{r}"), values));
        }
        for (k, r) in c.kept.iter().zip(&c.realizations) {
            out.push(column(format!("realization_{k}"), r));
        }
        Some(out)
    }

    fn restore(&mut self, found: Found) -> PyResult<()> {
        let c = &mut self.0;
        let each = |names: Vec<String>| -> PyResult<Vec<Vec<f64>>> {
            names.iter().map(|n| found.values(n)).collect()
        };
        c.mean = found.values("mean")?;
        c.variance = found.values("variance")?;
        c.probability_above = each(c.cutoffs.iter().map(|x| format!("p_above_{x}")).collect())?;
        c.mean_above = each(
            c.cutoffs
                .iter()
                .map(|x| format!("mean_above_{x}"))
                .collect(),
        )?;
        c.quantile_values = each(c.quantiles.iter().map(|q| format!("q{q}")).collect())?;
        c.precision = each(
            c.tolerances
                .iter()
                .map(|r| format!("precision_{r}"))
                .collect(),
        )?;
        c.realizations = each(c.kept.iter().map(|k| format!("realization_{k}")).collect())?;
        if let Some(g) = &self.1 {
            same_length(self.0.mean.len(), g.len(), "groups")?;
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
struct CategoricalMeta {
    n: usize,
    categories: usize,
    #[serde(with = "boitata_core::nonfinite")]
    proportions: Vec<Vec<f64>>,
    kept: Vec<usize>,
}

impl Serialize for CategoricalSummary {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let c = &self.0;
        CategoricalMeta {
            n: c.n,
            categories: c.probabilities.len(),
            proportions: c.proportions.clone(),
            kept: c.kept.clone(),
        }
        .serialize(s)
    }
}

impl<'de> Deserialize<'de> for CategoricalSummary {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let m = CategoricalMeta::deserialize(d)?;
        if m.proportions.len() != m.n || m.proportions.iter().any(|p| p.len() != m.categories) {
            return Err(serde::de::Error::custom(
                "proportions need n rows of categories",
            ));
        }
        Ok(Self(CoreCategorical {
            n: m.n,
            probabilities: vec![vec![]; m.categories],
            most_likely: vec![],
            entropy: vec![],
            proportions: m.proportions,
            kept: m.kept,
            realizations: vec![],
        }))
    }
}

impl Tabular for CategoricalSummary {
    fn columns(&self) -> Option<Columns> {
        let c = &self.0;
        let mut out = vec![
            persist::column("most_likely", c.most_likely.iter().map(|&k| k as f64)),
            persist::column("entropy", c.entropy.iter().copied()),
        ];
        for (k, p) in c.probabilities.iter().enumerate() {
            out.push(persist::column(
                &format!("probability_{k}"),
                p.iter().copied(),
            ));
        }
        for (k, r) in c.kept.iter().zip(&c.realizations) {
            let r = r.iter().map(|&v| v as f64);
            out.push(persist::column(&format!("realization_{k}"), r));
        }
        Some(out)
    }

    fn restore(&mut self, found: Found) -> PyResult<()> {
        let c = &mut self.0;
        c.most_likely = found.indices("most_likely")?;
        c.entropy = found.values("entropy")?;
        c.probabilities = (0..c.probabilities.len())
            .map(|k| found.values(&format!("probability_{k}")))
            .collect::<PyResult<_>>()?;
        c.realizations = c
            .kept
            .iter()
            .map(|k| found.indices(&format!("realization_{k}")))
            .collect::<PyResult<_>>()?;
        Ok(())
    }
}
/// Realizations of a turning-bands factor built together: their bands take
/// about 10 MB each.
const MULTIVARIATE_BATCH: usize = 8;

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Factor {
    Sgs(CoreVariogram, Vec<estimation::Search>),
    Bands(CoreVariogram, Box<TurningBandsParams>),
}

struct Factors {
    transform: simulation::Decorrelation,
    locs: Vec<Point>,
    columns: Vec<Vec<f64>>,
    weights: Option<Vec<f64>>,
    holes: Option<Vec<u32>>,
    imputed: Option<(transforms::GaussianImputer, Vec<Vec<f64>>)>,
    /// One conditioning per variable; empty when none of them has a trend.
    trends: Vec<Option<simulation::TrendConditioning>>,
}

/// One trend column per variable: an array or a column name, or None for a
/// variable without a trend. None for the whole argument when nothing has one.
fn trend_columns(
    container: Option<&Bound<PyAny>>,
    trend: Option<&Bound<PyAny>>,
    rows: usize,
    variables: usize,
) -> PyResult<Option<Vec<Option<Vec<f64>>>>> {
    let Some(trend) = trend else {
        return Ok(None);
    };
    let items = trend.try_iter().map_err(|_| {
        invalid(format!(
            "trend must have {variables} columns, one per variable"
        ))
    })?;
    let items: Vec<Bound<PyAny>> = items.collect::<PyResult<_>>()?;
    if items.len() != variables {
        return Err(invalid(format!(
            "trend must have {variables} columns, one per variable"
        )));
    }
    let mut columns = Vec::with_capacity(variables);
    for item in &items {
        if item.is_none() {
            columns.push(None);
            continue;
        }
        let values = finite(&args::column(container, item, "trend")?, "trend")?;
        same_length(rows, values.len(), "trend")?;
        columns.push(Some(values));
    }
    Ok(Some(columns))
}

/// Node trends aligned with `fitted`: None where that variable has no trend.
fn node_trends(
    fitted: &[Option<simulation::TrendConditioning>],
    variables: usize,
    supplied: Option<Vec<Option<Vec<f64>>>>,
) -> PyResult<Option<Vec<Option<Vec<f64>>>>> {
    if !fitted.is_empty() && fitted.len() != variables {
        return Err(invalid(format!(
            "trend must have {variables} columns, one per variable"
        )));
    }
    let has: Vec<bool> = if fitted.is_empty() {
        vec![false; variables]
    } else {
        fitted.iter().map(Option::is_some).collect()
    };
    let Some(columns) = supplied else {
        if let Some(j) = has.iter().position(|&needed| needed) {
            return Err(invalid(format!(
                "variable {j} was fitted with a trend; give its trend at the targets"
            )));
        }
        return Ok(None);
    };
    for (j, (needed, given)) in has.iter().zip(&columns).enumerate() {
        match (needed, given.is_some()) {
            (true, false) => {
                return Err(invalid(format!(
                    "variable {j} was fitted with a trend; give its trend at the targets"
                )));
            }
            (false, true) => {
                return Err(invalid(format!(
                    "a trend for variable {j} at the targets needs one at fit"
                )));
            }
            _ => {}
        }
    }
    if columns.iter().any(Option::is_some) {
        Ok(Some(columns))
    } else {
        Ok(None)
    }
}

/// The parameters of a MultivariateSimulation: its template's JSON, its
/// factors and, once fitted, the fitted transforms.
#[derive(Serialize, Deserialize)]
struct MultivariateState<F, D, I, C> {
    transform: serde_json::Value,
    factors: F,
    #[serde(skip_serializing_if = "Option::is_none")]
    decorrelation: Option<D>,
    #[serde(skip_serializing_if = "Option::is_none")]
    imputer: Option<I>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    units: Vec<Option<String>>,
    #[serde(default = "classes")]
    classes: usize,
    #[serde(default = "no_conditioning", skip_serializing_if = "Vec::is_empty")]
    trends: Vec<Option<C>>,
}

impl Serialize for MultivariateSimulation {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::Error;
        let template =
            Python::attach(|py| crate::transforms::decorrelation_json(self.transform.bind(py)))
                .map_err(S::Error::custom)?;
        let fitted = self.fitted.as_ref();
        MultivariateState {
            transform: serde_json::from_str(&template).map_err(S::Error::custom)?,
            factors: &self.factors,
            decorrelation: fitted.map(|f| &f.transform),
            imputer: fitted.and_then(|f| f.imputed.as_ref().map(|i| &i.0)),
            units: self.units.clone(),
            classes: self.classes,
            trends: fitted.map(|f| f.trends.clone()).unwrap_or_default(),
        }
        .serialize(s)
    }
}

impl<'de> Deserialize<'de> for MultivariateSimulation {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        use serde::de::Error;
        let state: MultivariateState<
            Vec<Factor>,
            simulation::Decorrelation,
            transforms::GaussianImputer,
            simulation::TrendConditioning,
        > = MultivariateState::deserialize(d)?;
        if state.factors.is_empty() {
            return Err(D::Error::custom("need one simulator per factor"));
        }
        let template = state.transform.to_string();
        let transform =
            Python::attach(|py| crate::transforms::decorrelation_from_json(py, &template))
                .map_err(D::Error::custom)?;
        let fitted = state.decorrelation.map(|transform| Factors {
            transform,
            locs: vec![],
            columns: vec![],
            weights: None,
            holes: None,
            imputed: state.imputer.map(|i| (i, vec![])),
            trends: state.trends,
        });
        Ok(Self {
            transform,
            factors: state.factors,
            fitted,
            units: state.units,
            classes: state.classes,
        })
    }
}

impl Tabular for MultivariateSimulation {
    fn columns(&self) -> Option<Columns> {
        self.fitted.as_ref().map(|f| {
            let n = f.locs.len();
            let mut columns = persist::point_columns(f.locs.iter().copied());
            match &f.imputed {
                None => columns.extend(
                    f.columns
                        .iter()
                        .enumerate()
                        .map(|(j, c)| persist::column(&format!("factor_{j}"), c.iter().copied())),
                ),
                Some((_, data)) => columns.extend((0..self.factors.len()).map(|j| {
                    let values = data.iter().map(|r| Some(r[j]).filter(|v| !v.is_nan()));
                    (format!("variable_{j}"), values.collect())
                })),
            }
            let weights = (0..n).map(|i| f.weights.as_ref().map(|w| w[i])).collect();
            columns.push(("weight".into(), weights));
            columns.push(hole_column(f.holes.as_deref(), n));
            columns
        })
    }

    fn restore(&mut self, found: Found) -> PyResult<()> {
        let p = self.factors.len();
        let f = self
            .fitted
            .as_mut()
            .ok_or_else(|| invalid("fitted without a fitted transform"))?;
        let locs = found.points()?;
        match &mut f.imputed {
            None => {
                f.columns = (0..p)
                    .map(|j| found.values(&format!("factor_{j}")))
                    .collect::<PyResult<_>>()?;
            }
            Some((_, data)) => {
                let columns = (0..p)
                    .map(|j| found.optional(&format!("variable_{j}")))
                    .collect::<PyResult<Vec<_>>>()?;
                *data = (0..locs.len())
                    .map(|i| columns.iter().map(|c| c[i].unwrap_or(f64::NAN)).collect())
                    .collect();
                f.columns = vec![vec![]; p];
            }
        }
        f.weights = found.optional("weight")?.into_iter().collect();
        f.holes = holes_from(&found, locs.len())?;
        f.locs = locs;
        Ok(())
    }
}

/// Several correlated variables simulated through independent factors.
///
/// Every realization simulates each factor with its own seed, back-transforms
/// the factors together at the nodes, and only then averages to blocks.
///
/// With a trend at `fit`, one column per variable (`None` for a variable
/// without one), each trended variable is normal-scored within `classes`
/// equal-probability classes of its own trend, the stepwise conditional
/// transform SGS uses. The joint transform and the factor simulations run on
/// those trend-free scores, and each node is back-transformed with its own
/// trend before any averaging to blocks.
///
/// Parameters
/// ----------
/// transform : PCA, MAF, StepwiseConditional or PPMT
///     Template, fitted afresh by `fit`, that turns the variables into
///     factors. PPMT, which also makes them Gaussian and takes declustering
///     weights, is the usual choice.
/// simulators : sequence of SGS or TurningBands
///     One per factor, in factor order, each with the normal-score variogram
///     of its factor. With a trend, that variogram is of the factor of the
///     trend-free scores.
/// classes : int, default 10
///     Equal-probability classes of each trend, as in SGS.
#[pyclass(module = "boitata", name = "MultivariateSimulation")]
pub struct MultivariateSimulation {
    transform: Py<PyAny>,
    factors: Vec<Factor>,
    fitted: Option<Factors>,
    /// Unit of each fitted variable, carried by its summary.
    units: Vec<Option<String>>,
    classes: usize,
}

#[pymethods]
impl MultivariateSimulation {
    /// Writes arrays as Parquet columns and parameters as JSON in the file
    /// metadata; `from_parquet` reads it back.
    fn to_parquet(&self, path: std::path::PathBuf) -> PyResult<()> {
        crate::persist::to_parquet(<Self as pyo3::PyClass>::NAME, self, &path)
    }

    /// Reads `to_parquet` output; raises InvalidInput on another class's file
    /// or a newer format.
    #[staticmethod]
    fn from_parquet(path: std::path::PathBuf) -> PyResult<Self> {
        crate::persist::from_parquet(<Self as pyo3::PyClass>::NAME, &path)
    }

    fn _state(&self) -> PyResult<(String, Option<crate::persist::Columns>)> {
        crate::persist::state(<Self as pyo3::PyClass>::NAME, self)
    }

    fn _meta(&self) -> PyResult<String> {
        crate::persist::meta(<Self as pyo3::PyClass>::NAME, self)
    }

    #[staticmethod]
    fn _from_state(meta: &str, columns: Option<crate::persist::Columns>) -> PyResult<Self> {
        crate::persist::from_state(<Self as pyo3::PyClass>::NAME, meta, columns)
    }

    #[new]
    #[pyo3(signature = (transform, simulators, *, classes=10))]
    fn new(
        transform: &Bound<PyAny>,
        simulators: Vec<Bound<PyAny>>,
        classes: usize,
    ) -> PyResult<Self> {
        if !crate::transforms::is_decorrelation(transform) {
            return Err(invalid(crate::transforms::NOT_DECORRELATION));
        }
        if simulators.is_empty() {
            return Err(invalid("need one simulator per factor"));
        }
        let factors = simulators
            .iter()
            .map(|s| {
                if let Ok(s) = s.cast::<Sgs>() {
                    let s = s.borrow();
                    let search = s
                        .search
                        .iter()
                        .map(|x| x.clone().plain("MultivariateSimulation"));
                    Ok(Factor::Sgs(
                        s.variogram.clone(),
                        search.collect::<PyResult<_>>()?,
                    ))
                } else if let Ok(s) = s.cast::<TurningBands>() {
                    let s = s.borrow();
                    let search = s.search.clone().map(|x| x.plain("MultivariateSimulation"));
                    // `memory` is set from the budget at each simulate.
                    let params = s.params(0, search.transpose()?, simulation::DEFAULT_MEMORY);
                    Ok(Factor::Bands(s.variogram.clone(), Box::new(params)))
                } else {
                    Err(invalid("simulators must be SGS or TurningBands"))
                }
            })
            .collect::<PyResult<_>>()?;
        Ok(Self {
            transform: transform.clone().unbind(),
            factors,
            fitted: None,
            units: vec![],
            classes,
        })
    }

    /// Fits the transform to the data, then each simulator to its factor.
    /// Samples missing a variable are dropped with a warning, unless
    /// `impute`; of samples sharing a location, the first is kept, with a
    /// warning naming their holes.
    ///
    /// Parameters
    /// ----------
    /// coords : array_like, shape (n, 2) or (n, 3), PointSet or BlockModel
    /// data : array_like, shape (n, variables), or list of str
    ///     One column per simulator, or the columns of `coords` holding them;
    ///     NaN or null marks a missing variable.
    /// weights : array_like or str, optional
    ///     Declustering weights, for the transform when it takes them (PCA,
    ///     StepwiseConditional, PPMT) and for each factor's normal scores.
    /// holes : array_like or str, optional
    ///     Drill-hole ids or names, for `max_per_hole` and the warning on
    ///     samples sharing a location.
    /// impute : bool or GaussianImputer, optional
    ///     Keep samples missing some variables: a `GaussianImputer` fitted to
    ///     the data fills them afresh in every realization, so the imputation
    ///     uncertainty reaches the realizations. Given an imputer, its
    ///     `components`, `spatial` and `neighbors` are used, so with `spatial` the gaps
    ///     also follow nearby samples. The transform is fitted to the complete samples.
    ///     Samples missing every variable are dropped. With a trend, the
    ///     imputer fills the trend-free scores.
    /// trend : sequence of array_like or str, optional
    ///     One trend column per variable at the data, from any model or
    ///     estimator, or None for a variable without a trend. An entry is an
    ///     array or the column of `coords` holding it, as `trend` of SGS.
    ///     `simulate` then needs that variable's trend at the targets.
    #[pyo3(signature = (coords, data, *, weights=None, holes=None, impute=None, trend=None))]
    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        coords: &Bound<PyAny>,
        data: &Bound<PyAny>,
        weights: Option<&Bound<PyAny>>,
        holes: Option<&Bound<PyAny>>,
        impute: Option<&Bound<PyAny>>,
        trend: Option<&Bound<PyAny>>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let py = coords.py();
        let template = match impute {
            None => None,
            Some(t) => match t.cast::<crate::transforms::GaussianImputer>() {
                Ok(t) => Some(Some(t.borrow())),
                Err(_) => t
                    .extract::<bool>()
                    .map_err(|_| invalid("impute must be a bool or a GaussianImputer"))?
                    .then_some(None),
            },
        };
        let impute = template.is_some();
        slf.units = match data.extract::<Vec<String>>() {
            Ok(names) => names
                .iter()
                .map(|n| crate::units::of(&pyo3::types::PyString::new(py, n), Some(coords)))
                .collect::<PyResult<_>>()?,
            Err(_) => vec![],
        };
        let data = match data.extract::<Vec<String>>() {
            Ok(names) => {
                let columns = names
                    .iter()
                    .map(|n| floats(&args::named(Some(coords), n, "data")?, "data"))
                    .collect::<PyResult<Vec<_>>>()?;
                let n = columns.first().map_or(0, Vec::len);
                (0..n)
                    .map(|i| columns.iter().map(|c| c[i]).collect())
                    .collect()
            }
            Err(_) => rows(data, "data")?,
        };
        let p = slf.factors.len();
        if data.iter().any(|r: &Vec<f64>| r.len() != p) {
            return Err(invalid(format!(
                "data must have {p} columns, one per simulator"
            )));
        }
        let locs = points(coords)?;
        same_length(locs.len(), data.len(), "data")?;
        let weights = optional_finite(resolve(coords, weights, "weights")?.as_ref(), "weights")?;
        if let Some(w) = &weights {
            same_length(data.len(), w.len(), "weights")?;
        }
        let holes = args::holes(resolve(coords, holes, "holes")?.as_ref(), data.len())?;
        let trend = trend_columns(Some(coords), trend, data.len(), p)?;
        let complete = |data: &[Vec<f64>]| -> Vec<usize> {
            (0..data.len())
                .filter(|&i| data[i].iter().all(|v| v.is_finite()))
                .collect()
        };
        let usable: Vec<usize> = if impute {
            (0..data.len())
                .filter(|&i| data[i].iter().any(|v| v.is_finite()))
                .collect()
        } else {
            complete(&data)
        };
        let missing = data.len() - usable.len();
        if missing > 0 {
            let what = if impute { "every" } else { "a" };
            let message = format!("{missing} samples miss {what} variable; dropped them");
            crate::warn(py, message)?;
        }
        let (data, locs) = (pick(&data, &usable), pick(&locs, &usable));
        let weights = weights.map(|w| pick(&w, &usable));
        let holes = holes.map(|(names, ids)| (pick(&names, &usable), pick(&ids, &usable)));
        let trend = trend.map(|cols| {
            cols.into_iter()
                .map(|c| c.map(|v| pick(&v, &usable)))
                .collect::<Vec<_>>()
        });
        let refs = trend.as_ref().and_then(|cols| {
            (!data.is_empty() && cols.iter().any(Option::is_some))
                .then(|| cols.iter().map(|c| c.as_deref()).collect::<Vec<_>>())
        });
        let (data, trends) = if let Some(refs) = refs.as_ref() {
            simulation::condition_variables(&data, refs, weights.as_deref(), slf.classes)
                .map_err(err)?
        } else {
            (data, Vec::new())
        };
        let full = complete(&data);
        let transform = crate::transforms::decorrelation(
            slf.transform.bind(py),
            &pick(&data, &full),
            weights.as_ref().map(|w| pick(w, &full)).as_deref(),
            &pick(&locs, &full),
        )?;
        let keep = distinct(py, &locs, holes.as_ref().map(|h| &h.0[..]))?;
        let imputed = match template {
            None => None,
            Some(t) => {
                let imputer = match t {
                    Some(t) => t.fit_like(&data, weights.as_deref())?,
                    None => transforms::GaussianImputer::fit(&data, weights.as_deref())
                        .map_err(invalid)?,
                };
                Some((imputer, pick(&data, &keep)))
            }
        };
        let factors = match imputed {
            Some(_) => vec![],
            None => transform.forward(&pick(&data, &keep)),
        };
        slf.fitted = Some(Factors {
            transform,
            locs: pick(&locs, &keep),
            columns: (0..p)
                .map(|j| factors.iter().map(|r| r[j]).collect())
                .collect(),
            weights: weights.map(|w| pick(&w, &keep)),
            holes: holes.map(|h| pick(&h.1, &keep)),
            imputed,
            trends,
        });
        Ok(slf)
    }

    /// Summaries of `n` realizations of every variable.
    ///
    /// Parameters are those of `SGS.simulate`; `anisotropy` needs SGS for
    /// every factor. Factor `j` of realization `k` is simulated with a seed
    /// mixed from `seed`, `k` and `j`, so no two factors share random numbers.
    /// `memory`, the bytes the run may take (at least 1, default 70 % of the
    /// memory available now), bounds the realizations simulated at once and
    /// the bands of turning-bands factors; a run that does not fit even one
    /// realization at a time raises InvalidInput. Realizations do not depend
    /// on `memory`. `trend`, one entry per variable, is that variable's trend
    /// at the targets when it was fitted with one: an array, or the name of a
    /// column of PointSet or BlockModel targets, and None for a variable
    /// fitted without one. Each node takes its trend back after the joint
    /// back-transform and before any averaging.
    ///
    /// Returns
    /// -------
    /// list of SimulationSummary
    ///     One per variable, in column order.
    #[pyo3(signature = (targets, *, n=100, seed=0, cutoffs=vec![], quantiles=vec![], keep=None, anisotropy=None, blocks=None, trend=None, memory=None, device=None))]
    #[allow(clippy::too_many_arguments)]
    fn simulate(
        &self,
        py: Python,
        targets: &Bound<PyAny>,
        n: usize,
        seed: u64,
        cutoffs: Vec<f64>,
        quantiles: Vec<f64>,
        keep: Option<&Bound<PyAny>>,
        anisotropy: Option<PyRef<crate::lva::LocalAnisotropy>>,
        blocks: Option<PyRef<PyBlockModel>>,
        trend: Option<&Bound<PyAny>>,
        memory: Option<f64>,
        device: Option<&str>,
    ) -> PyResult<Vec<SimulationSummary>> {
        let dev = resolve_device(device)?;
        let f = self.fitted.as_ref().ok_or_else(not_fitted)?;
        let grid = crate::estimation::leveled(targets, f.locs.iter().copied())?;
        let supplied = trend_columns(Some(targets), trend, grid.len(), self.factors.len())?;
        let trend_at = node_trends(&f.trends, self.factors.len(), supplied)?;
        let support = support(targets, &grid, blocks)?;
        if anisotropy.is_some() && self.factors.iter().any(|f| matches!(f, Factor::Bands(..))) {
            return Err(invalid("anisotropy needs SGS for every factor"));
        }
        let local = anisotropy.map(|a| a.at_targets(&grid));
        let options = ContinuousOptions {
            cutoffs,
            quantiles,
            keep: keep_arg(keep)?,
            tonnage: None,
            tolerances: vec![],
        };
        let bands_only = !grid.is_empty()
            && self.factors.iter().all(|factor| {
                matches!(factor, Factor::Bands(_, params)
                    if f.imputed.is_none() || params.search.high_grade.is_none())
            });
        let factor_vgs: Vec<&CoreVariogram> = self
            .factors
            .iter()
            .map(|factor| match factor {
                Factor::Bands(vg, _) | Factor::Sgs(vg, _) => vg,
            })
            .collect();
        let has_high_grade_or_soft = self.factors.iter().any(|factor| match factor {
            Factor::Bands(_, params) => {
                params.search.high_grade.is_some() || params.search.soft.is_some()
            }
            Factor::Sgs(_, searches) => searches
                .iter()
                .any(|s| s.high_grade.is_some() || s.soft.is_some()),
        });
        let gpu_why = simulation::gpu::multivariate_gpu_unsupported(
            &f.transform,
            bands_only,
            &factor_vgs,
            has_high_grade_or_soft,
            &options,
            local.is_some(),
            support.is_some(),
            trend_at.is_some(),
            f.imputed.is_some(),
        );
        let use_gpu = match dev {
            simulation::Device::Cpu => false,
            simulation::Device::Gpu => {
                if let Some(why) = gpu_why {
                    return Err(invalid(format!(
                        "device='gpu' does not yet support {why} for MultivariateSimulation; use device='cpu' or 'auto'"
                    )));
                }
                true
            }
            simulation::Device::Auto => gpu_why.is_none() && simulation::gpu_available(),
        };
        if use_gpu {
            let gpu_mem = gpu_memory_budget(memory)?;
            let specs: Vec<(&CoreVariogram, &TurningBandsParams)> = self
                .factors
                .iter()
                .map(|factor| match factor {
                    Factor::Bands(vg, params) => (vg, params.as_ref()),
                    Factor::Sgs(..) => unreachable!("checked"),
                })
                .collect();
            return py
                .detach(|| {
                    simulation::multivariate_gpu_summary(
                        &f.locs,
                        &f.columns,
                        f.weights.as_deref(),
                        f.holes.as_deref(),
                        &grid,
                        &specs,
                        &f.transform,
                        n,
                        seed,
                        &options,
                        gpu_mem,
                    )
                })
                .map(|s| {
                    s.into_iter()
                        .enumerate()
                        .map(|(j, s)| {
                            let unit = self.units.get(j).cloned().flatten();
                            SimulationSummary(s, None, unit, None)
                        })
                        .collect()
                })
                .map_err(err);
        }
        let p = self.factors.len();
        let budget = memory_budget(py, memory)?;
        let fixed = p as u64 * options.bytes(support.as_ref().map_or(grid.len(), |s| s.len()), n);
        // A realization's factor columns, their rows, the rows back-transformed
        // and its values, per node.
        let rows_bytes = grid.len() as u64 * (32 * p as u64 + 80);
        let (lo, hi) = simulation::bounds(&grid);
        let (data_lo, data_hi) = simulation::bounds(&f.locs);
        let (wide_lo, wide_hi) = (
            std::array::from_fn::<f64, 3, _>(|i| lo[i].min(data_lo[i])),
            std::array::from_fn::<f64, 3, _>(|i| hi[i].max(data_hi[i])),
        );
        // Bytes of the bands of factor `j` over `lo..hi` beside the
        // realizations (`.0`), and for each realization (`.1`).
        let bands = |j: usize, lo, hi| -> PyResult<(u64, u64)> {
            let Factor::Bands(variogram, params) = &self.factors[j] else {
                return Ok((0, 0));
            };
            let at = |r| simulation::band_bytes(lo, hi, variogram, params, r).map_err(err);
            let (one, two) = (at(1)?, at(2)?);
            let each = two.saturating_sub(one);
            Ok((one.saturating_sub(each), each))
        };
        let summaries = |s: simulation::Result<Vec<simulation::ContinuousSummary>>| {
            s.map(|s| {
                s.into_iter()
                    .enumerate()
                    .map(|(j, s)| {
                        let unit = self.units.get(j).cloned().flatten();
                        SimulationSummary(s, None, unit, None)
                    })
                    .collect()
            })
            .map_err(err)
        };
        let with_memory = |params: &TurningBandsParams, memory: u64| TurningBandsParams {
            memory,
            ..params.clone()
        };
        if bands_only {
            let (mut band_fixed, mut band_each) = (0, 0);
            for j in 0..p {
                let (a, b) = bands(j, lo, hi)?;
                (band_fixed, band_each) = (band_fixed.max(a), band_each.max(b));
            }
            let at_nodes = 8 * (grid.len() + f.locs.len()) as u64;
            let batch = simulation::in_flight(
                fixed + band_fixed,
                rows_bytes + band_each + at_nodes,
                budget,
                MULTIVARIATE_BATCH.min(n),
            )
            .map_err(err)?;
            let memory = budget.saturating_sub(fixed + batch as u64 * rows_bytes);
            let params: Vec<Option<TurningBandsParams>> = self
                .factors
                .iter()
                .map(|factor| match factor {
                    Factor::Bands(_, params) => Some(with_memory(params, memory)),
                    Factor::Sgs(..) => None,
                })
                .collect();
            let node_trends = trend_at.as_ref().map(|at_nodes| simulation::NodeTrends {
                conditioning: &f.trends,
                at_nodes,
            });
            return summaries(py.detach(|| {
                simulation::multivariate_batched(
                    n,
                    p,
                    &f.transform,
                    &options,
                    support.as_ref(),
                    batch,
                    node_trends.as_ref(),
                    |j, ks| {
                        let (Factor::Bands(variogram, _), Some(params)) =
                            (&self.factors[j], &params[j])
                        else {
                            unreachable!("checked")
                        };
                        let values: Vec<Vec<f64>> = match &f.imputed {
                            None => vec![f.columns[j].clone()],
                            Some((imputer, data)) => ks
                                .clone()
                                .map(|k| {
                                    let rows = imputer
                                        .impute(
                                            data,
                                            Some(&f.locs),
                                            simulation::factor_seed(seed, k, p),
                                        )
                                        .map_err(|e| {
                                            simulation::SimError::Transform(e.to_string())
                                        })?;
                                    Ok(f.transform.forward(&rows).iter().map(|r| r[j]).collect())
                                })
                                .collect::<simulation::Result<_>>()?,
                        };
                        let seeds: Vec<u64> = ks
                            .clone()
                            .map(|k| simulation::factor_seed(seed, k, j))
                            .collect();
                        simulation::TurningBandsEnsemble::with_realizations(
                            &f.locs,
                            &values,
                            f.weights.as_deref(),
                            f.holes.as_deref(),
                            lo,
                            hi,
                            variogram,
                            params,
                            &seeds,
                        )?
                        .realizations(0..ks.len(), &grid, |_| None, None)
                    },
                )
            }));
        }
        let mut most = 0;
        for j in 0..p {
            let bytes = match &self.factors[j] {
                Factor::Sgs(_, search) => grid.len() as u64 * sequential_node_bytes(search.len()),
                Factor::Bands(..) => {
                    let (a, b) = bands(j, wide_lo, wide_hi)?;
                    a + b + 8 * f.locs.len() as u64 + 32 * grid.len() as u64
                }
            };
            most = most.max(bytes);
        }
        let in_flight = simulation::in_flight(fixed, rows_bytes + most, budget, n).map_err(err)?;
        // Each realization in flight gets its share of the budget for its
        // bands.
        let share = (budget - fixed) / in_flight as u64 - rows_bytes;
        let node_trends = trend_at.as_ref().map(|at_nodes| simulation::NodeTrends {
            conditioning: &f.trends,
            at_nodes,
        });
        summaries(py.detach(|| {
            simulation::multivariate_bounded(
                n,
                seed,
                self.factors.len(),
                &f.transform,
                &options,
                support.as_ref(),
                in_flight,
                node_trends.as_ref(),
                |k, j, factor| {
                    let drawn: Vec<f64>;
                    let values = match &f.imputed {
                        None => &f.columns[j],
                        Some((imputer, data)) => {
                            let p = self.factors.len();
                            let rows = imputer
                                .impute(data, Some(&f.locs), simulation::factor_seed(seed, k, p))
                                .map_err(|e| simulation::SimError::Transform(e.to_string()))?;
                            drawn = f.transform.forward(&rows).iter().map(|r| r[j]).collect();
                            &drawn
                        }
                    };
                    let (seed, locs) = (factor, &f.locs);
                    let (weights, holes) = (f.weights.as_deref(), f.holes.as_deref());
                    Ok(match &self.factors[j] {
                        Factor::Sgs(variogram, search) => {
                            let params = SgsParams {
                                search: search.clone(),
                                seed,
                            };
                            simulation::sgs(
                                locs,
                                values,
                                weights,
                                holes,
                                &grid,
                                variogram,
                                &params,
                                local.as_ref(),
                            )?
                        }
                        Factor::Bands(variogram, params) => {
                            let params = TurningBandsParams {
                                seed,
                                ..with_memory(params, share)
                            };
                            simulation::turning_bands(
                                locs, values, weights, holes, &grid, variogram, &params,
                            )?
                        }
                    }
                    .values)
                },
            )
        }))
    }

    fn __repr__(&self) -> String {
        format!(
            "MultivariateSimulation(factors={}, fitted={})",
            self.factors.len(),
            self.fitted.is_some()
        )
    }
}

fn resolve_device(device: Option<&str>) -> PyResult<simulation::Device> {
    match device {
        Some(name) => simulation::Device::parse(name).map_err(|e| invalid(e.to_string())),
        None => Ok(simulation::default_device()),
    }
}

/// Whether a usable GPU compute adapter is available.
#[pyfunction]
fn gpu_available() -> bool {
    simulation::gpu_available()
}

/// Information about the active GPU compute adapter, or None if unavailable.
#[pyfunction]
fn gpu_info<'py>(py: Python<'py>) -> PyResult<Option<Bound<'py, pyo3::types::PyDict>>> {
    let Some(info) = simulation::gpu_info() else {
        return Ok(None);
    };
    let d = pyo3::types::PyDict::new(py);
    d.set_item("name", info.name)?;
    d.set_item("backend", info.backend)?;
    d.set_item("device_type", info.device_type)?;
    d.set_item("driver", info.driver)?;
    d.set_item("max_buffer_size", info.max_buffer_size)?;
    d.set_item(
        "max_storage_buffer_binding_size",
        info.max_storage_buffer_binding_size,
    )?;
    d.set_item(
        "max_compute_invocations_per_workgroup",
        info.max_compute_invocations_per_workgroup,
    )?;
    Ok(Some(d))
}

/// Process-wide default execution device: ``"cpu"``, ``"gpu"``, or ``"auto"``.
#[pyfunction]
fn default_device() -> &'static str {
    simulation::default_device().as_str()
}

/// Sets the process-wide default execution device (``"cpu"``, ``"gpu"``, or ``"auto"``).
#[pyfunction]
fn set_default_device(device: &str) -> PyResult<()> {
    let parsed = simulation::Device::parse(device).map_err(|e| invalid(e.to_string()))?;
    simulation::set_default_device(parsed);
    Ok(())
}

pub fn register(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<MultivariateSimulation>()?;
    m.add_class::<Sgs>()?;
    m.add_class::<Dss>()?;
    m.add_class::<TurningBands>()?;
    m.add_class::<Sis>()?;
    m.add_class::<Plurigaussian>()?;
    m.add_function(wrap_pyfunction!(gpu_available, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_info, m)?)?;
    m.add_function(wrap_pyfunction!(default_device, m)?)?;
    m.add_function(wrap_pyfunction!(set_default_device, m)?)?;
    m.add_function(wrap_pyfunction!(gibbs, m)?)?;
    m.add_function(wrap_pyfunction!(localize, m)?)?;
    m.add_function(wrap_pyfunction!(object_training_image, m)?)?;
    m.add_function(wrap_pyfunction!(correct_distribution, m)?)?;
    m.add_function(wrap_pyfunction!(select_realizations, m)?)?;
    m.add_function(wrap_pyfunction!(_realization_seed, m)?)?;
    m.add_function(wrap_pyfunction!(_gaussian_field, m)?)?;
    m.add_function(wrap_pyfunction!(_summary_rows, m)?)?;
    m.add_class::<SimulationSummary>()?;
    m.add_class::<CategoricalSummary>()?;
    m.add_class::<ImageQuilting>()?;
    Ok(())
}

/// SNESIM (Strebelle, 2002): categories, or classes of values, simulated from
/// the patterns of a training image.
///
/// The patterns around each cell of the image are counted once into search
/// trees, one per multigrid level and template class, on `simulate`. A node
/// reads the categories at the `template_size` cells nearest to it and draws
/// its own from the image's counts of that data event. Patterns are read in
/// cell index space, so the targets' cells match the image's cells one to
/// one, unless `simulate` turns or stretches them with local anisotropy.
///
/// Parameters
/// ----------
/// ti : BlockModel or dict
///     Regular or masked training image; null and masked-out cells are not
///     patterns. A dict ``{domain: (model, column)}`` gives each domain its
///     own image, picked by `domains` or `domain_column` in `simulate`; the
///     images share one code set, 0 to the largest code of any of them.
/// column : str, optional
///     Column of `ti` holding category codes, integers 0 to 254; required
///     with one image, left out with a dict.
/// template_size : int, default 40
///     Cells every node reads, nearest first.
/// n_levels : int, default 3
///     Coarse grids above the finest, at spacings ``2^L``; half of the
///     template of a coarse level stays next to the node, where it sees hard
///     data, the rest spreads over the level's grid. 0 uses the finest grid
///     only.
/// min_replicates : int, default 10
///     Fewest replicates of a data event in the image; the farthest informed
///     cells are dropped until enough remain, down to the image's
///     proportions.
/// target_proportions : sequence of float, optional
///     Proportion of each code ``0..k``, summing to 1, that a servosystem
///     steers each realization towards.
/// servo : float, default 0.5
///     Servosystem strength in [0, 1): a node draws from
///     ``P(c) + servo / (1 - servo) * (target(c) - current(c))``; 0 switches
///     it off.
/// angle_step : float, default 10.0
///     Degrees the local angles of `simulate`'s `anisotropy` are rounded to;
///     the logarithm of each affinity is rounded to `angle_step` in radians
///     (factors about 1.19 apart at 10), so that either rounding moves a
///     template cell at distance ``r`` by about ``r * angle_step``. Each
///     distinct rounded (image, angles, affinity) is a template class with
///     search trees of its own; a wider step makes fewer.
/// categorical : bool, optional
///     Whether `column` holds codes or continuous values. By default it is
///     categorical when every value is an integer from 0 to 254.
/// cutoffs : sequence of float, optional
///     Strictly ascending values cutting a continuous image into classes,
///     which SNESIM simulates as categories. Each simulated cell then takes
///     the value of a cell of its image in its class: of 32 drawn at random,
///     the one whose 8 nearest neighbors best match the values already
///     simulated around it. By default the quartiles of the image's values;
///     few classes keep the patterns frequent enough to count. Ignored for a
///     categorical image.
///
/// Examples
/// --------
/// >>> grid = bt.BlockModel((0, 0), (1, 1), (80, 80))
/// >>> ti = bt.object_training_image(
/// ...     grid,
/// ...     [{"shape": "channel", "code": 1, "proportion": 0.3, "width": 6,
/// ...       "azimuth": (80, 100), "amplitude": 6, "wavelength": 50}],
/// ... )
/// >>> summary = bt.SNESIM(ti, "facies", template_size=24).simulate(grid, n=4)
#[pyclass(module = "boitata", name = "SNESIM")]
pub struct Snesim {
    core: simulation::Snesim,
    /// Hard data: codes of a categorical image, else values.
    data: Option<(Vec<Point>, Vec<f64>)>,
    /// The domain of each training image, when `ti` was a dict.
    zones: Option<Vec<Label>>,
}

/// What a SNESIM file keeps: the training image's codes, 255 without data,
/// or its values, NaN without data, or those of each domain's image, and the
/// parameters.
#[derive(Serialize, Deserialize)]
struct SnesimState {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ti_dims: Option<[usize; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ti_codes: Option<Vec<u8>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ti_values: Option<Vec<Option<f32>>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    zone_images: Vec<ZoneImage>,
    #[serde(flatten)]
    params: simulation::SnesimParams,
}

#[derive(Serialize, Deserialize)]
struct ZoneImage {
    zone: Label,
    dims: [usize; 3],
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    codes: Vec<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    values: Option<Vec<Option<f32>>>,
}

/// A categorical image of `dims` from its `codes`, 255 without data, or a
/// continuous one from its `values`.
fn image_of_codes(
    dims: [usize; 3],
    codes: &[u8],
    values: Option<&[Option<f32>]>,
) -> Result<simulation::TrainingImage, String> {
    let cells: Vec<Option<f64>> = match values {
        Some(v) => v.iter().map(|v| v.map(f64::from)).collect(),
        None => codes
            .iter()
            .map(|&c| (c != simulation::NO_CODE).then_some(f64::from(c)))
            .collect(),
    };
    let column = std::sync::Arc::new(arrow_array::Float64Array::from(cells));
    let batch = arrow_array::RecordBatch::try_from_iter([("code", column as _)])
        .map_err(|e| e.to_string())?;
    let geometry = boitata_core::Geometry {
        origin: [0.0; 3],
        size: [1.0; 3],
        count: dims,
        rotation: [0.0; 3],
    };
    let model = boitata_core::BlockModel::regular(geometry, batch).map_err(|e| e.to_string())?;
    match values {
        Some(_) => simulation::TrainingImage::continuous(&model, "code"),
        None => simulation::TrainingImage::categorical(&model, "code"),
    }
    .map_err(|e| e.to_string())
}

impl Serialize for Snesim {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let images = self
            .core
            .continuous_images()
            .unwrap_or(self.core.training_images());
        let codes = |ti: &simulation::TrainingImage| ti.codes().unwrap_or_default().to_vec();
        let values = |ti: &simulation::TrainingImage| {
            ti.continuous_values()
                .map(|v| v.iter().map(|&x| (!x.is_nan()).then_some(x)).collect())
        };
        let state = match &self.zones {
            None => SnesimState {
                ti_dims: Some(images[0].dims()),
                ti_codes: Some(codes(&images[0])),
                ti_values: values(&images[0]),
                zone_images: Vec::new(),
                params: self.core.params().clone(),
            },
            Some(zones) => SnesimState {
                ti_dims: None,
                ti_codes: None,
                ti_values: None,
                zone_images: zones
                    .iter()
                    .zip(images)
                    .map(|(zone, ti)| ZoneImage {
                        zone: zone.clone(),
                        dims: ti.dims(),
                        codes: codes(ti),
                        values: values(ti),
                    })
                    .collect(),
                params: self.core.params().clone(),
            },
        };
        state.serialize(s)
    }
}

impl<'de> Deserialize<'de> for Snesim {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        use serde::de::Error;
        let state = SnesimState::deserialize(d)?;
        let (images, zones) = match (state.ti_dims, state.ti_codes) {
            (Some(dims), Some(codes)) => (
                vec![image_of_codes(dims, &codes, state.ti_values.as_deref())],
                None,
            ),
            _ => {
                let images = state
                    .zone_images
                    .iter()
                    .map(|z| image_of_codes(z.dims, &z.codes, z.values.as_deref()));
                let zones = state.zone_images.iter().map(|z| z.zone.clone());
                (images.collect(), Some(zones.collect()))
            }
        };
        let images = images
            .into_iter()
            .collect::<Result<Vec<_>, _>>()
            .map_err(D::Error::custom)?;
        let core = simulation::Snesim::zoned(images, state.params).map_err(D::Error::custom)?;
        Ok(Self {
            core,
            data: None,
            zones,
        })
    }
}

impl Tabular for Snesim {
    fn columns(&self) -> Option<Columns> {
        self.data.as_ref().map(|(locs, values)| {
            let mut columns = persist::point_columns(locs.iter().copied());
            columns.push(persist::column("value", values.iter().copied()));
            columns
        })
    }

    fn restore(&mut self, columns: Found) -> PyResult<()> {
        let (locs, values) = (columns.points()?, columns.values("value")?);
        same_length(locs.len(), values.len(), "value")?;
        self.data = Some((locs, self.checked(values)?));
        Ok(())
    }
}

#[pymethods]
impl Snesim {
    /// Writes arrays as Parquet columns and parameters as JSON in the file
    /// metadata; `from_parquet` reads it back.
    fn to_parquet(&self, path: std::path::PathBuf) -> PyResult<()> {
        crate::persist::to_parquet(<Self as pyo3::PyClass>::NAME, self, &path)
    }

    /// Reads `to_parquet` output; raises InvalidInput on another class's file
    /// or a newer format.
    #[staticmethod]
    fn from_parquet(path: std::path::PathBuf) -> PyResult<Self> {
        crate::persist::from_parquet(<Self as pyo3::PyClass>::NAME, &path)
    }

    fn _state(&self) -> PyResult<(String, Option<crate::persist::Columns>)> {
        crate::persist::state(<Self as pyo3::PyClass>::NAME, self)
    }

    fn _meta(&self) -> PyResult<String> {
        crate::persist::meta(<Self as pyo3::PyClass>::NAME, self)
    }

    #[staticmethod]
    fn _from_state(meta: &str, columns: Option<crate::persist::Columns>) -> PyResult<Self> {
        crate::persist::from_state(<Self as pyo3::PyClass>::NAME, meta, columns)
    }

    #[new]
    #[pyo3(signature = (ti, column=None, *, template_size=40, n_levels=3, min_replicates=10, target_proportions=None, servo=0.5, angle_step=10.0, categorical=None, cutoffs=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        ti: &Bound<PyAny>,
        column: Option<&str>,
        template_size: usize,
        n_levels: usize,
        min_replicates: u32,
        target_proportions: Option<Vec<f64>>,
        servo: f64,
        angle_step: f64,
        categorical: Option<bool>,
        cutoffs: Option<Vec<f64>>,
    ) -> PyResult<Self> {
        let image = |model: &PyBlockModel, column: &str| {
            let model = &model.0;
            match categorical {
                Some(true) => simulation::TrainingImage::categorical(model, column),
                Some(false) => simulation::TrainingImage::continuous(model, column),
                None => simulation::TrainingImage::categorical(model, column)
                    .or_else(|_| simulation::TrainingImage::continuous(model, column)),
            }
            .map_err(err)
        };
        let (images, zones) = match (ti.cast::<pyo3::types::PyDict>(), column) {
            (Ok(_), Some(_)) => {
                return Err(invalid(
                    "give column with one training image; a dict names each image's column",
                ));
            }
            (Ok(dict), None) => {
                if dict.is_empty() {
                    return Err(invalid(
                        "ti is an empty dict; give at least one training image",
                    ));
                }
                let (mut images, mut zones) = (vec![], vec![]);
                for (zone, value) in dict.iter() {
                    let label = args::label(&zone)?.ok_or_else(|| {
                        invalid(format!(
                            "domain {zone} is not a string, finite number or boolean"
                        ))
                    })?;
                    let (model, column): (PyRef<PyBlockModel>, String) =
                        value.extract().map_err(|_| {
                            invalid(format!("ti[{zone}] must be a (BlockModel, column) pair"))
                        })?;
                    images.push(image(&model, &column)?);
                    zones.push(label);
                }
                (images, Some(zones))
            }
            (Err(_), column) => {
                let model = ti.cast::<PyBlockModel>().map_err(|_| {
                    invalid("ti must be a BlockModel or a dict {domain: (BlockModel, column)}")
                })?;
                let column =
                    column.ok_or_else(|| invalid("give the column of ti holding the codes"))?;
                (vec![image(model.get(), column)?], None)
            }
        };
        let params = simulation::SnesimParams {
            template_size,
            n_levels,
            min_replicates,
            target_proportions,
            servo,
            angle_step,
            cutoffs,
        };
        Ok(Self {
            core: simulation::Snesim::zoned(images, params).map_err(err)?,
            data: None,
            zones,
        })
    }

    /// Template classes whose search trees the last `simulate` used: one
    /// per training image in use, times the distinct rounded local
    /// anisotropies.
    #[getter]
    fn n_classes(&self) -> usize {
        self.core.n_classes()
    }

    /// Whether the training images hold codes rather than continuous values.
    #[getter]
    fn categorical(&self) -> bool {
        !self.core.is_continuous()
    }

    /// Takes hard data: codes ``0..k`` of a categorical training image, or
    /// values of a continuous one, at `coords`. Each goes to the target cell
    /// holding it, several in one cell to their most frequent category or
    /// class (a cell keeps the mean of the values in that class), and every
    /// realization reproduces it; data outside the targets are ignored.
    /// Without `fit`, realizations are unconditional.
    ///
    /// Parameters
    /// ----------
    /// coords : array_like, PointSet or BlockModel
    ///     Data locations, ``(n, 2)`` or ``(n, 3)``.
    /// values : array_like or str
    ///     Code or value of each datum, or the column of `coords` holding
    ///     them.
    ///
    /// Returns
    /// -------
    /// SNESIM
    ///     This simulator.
    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        coords: &Bound<PyAny>,
        values: &Bound<PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let values = finite(&args::column(Some(coords), values, "values")?, "values")?;
        let locs = points(coords)?;
        same_length(locs.len(), values.len(), "values")?;
        slf.data = Some((locs, slf.checked(values)?));
        Ok(slf)
    }

    /// Summary of `n` realizations, each seeded from `seed` and its index,
    /// the same for any number of threads.
    ///
    /// Parameters
    /// ----------
    /// targets : BlockModel
    ///     Regular or masked grid; one category per row.
    /// n : int, default 100
    ///     Realizations.
    /// seed : int, default 0
    ///     Seed of the realizations.
    /// keep : bool or sequence of int, optional
    ///     Realizations to return beside the summary.
    /// soft : sequence of str or array_like, optional
    ///     Soft probabilities: one column of `targets` per category, in code
    ///     order, or an ``(n_targets, k)`` array. Each row is rescaled to sum
    ///     1; a row of nulls or NaN leaves its target without soft
    ///     information. They combine with the image's probabilities by
    ///     permanence of ratios, ``P(c) ∝ P_ti(c) * P_soft(c) / P0(c)``
    ///     (Journel, 2002), where ``P0`` is the image's proportions, or the
    ///     target proportions while the servosystem is on, so soft
    ///     probabilities equal to ``P0`` change nothing. Where the image and
    ///     the soft probabilities share no category, shorter data events are
    ///     tried. Hard data override them.
    /// anisotropy : LocalAnisotropy, optional
    ///     Turns and stretches the patterns at each target, taken from its
    ///     nearest location. At angles 0 the image's y axis runs north, along
    ///     the major axis, its x axis east, against the semi-major axis, and
    ///     its z axis up, along the minor axis; the angles (azimuth clockwise
    ///     from north, dip positive down, rake; azimuth only on a grid one
    ///     cell thick) turn them as they turn a variogram. The image's
    ///     structures grow by ``scale`` along its y axis, ``scale *
    ///     semi_ratio`` along x and ``scale * minor_ratio`` along z: ratios
    ///     and scales of 1 turn the patterns only. The image's cells are taken
    ///     to have the size of the targets' cells. Angles and affinities are
    ///     rounded by `angle_step`, and a template cell at grid offset ``g``,
    ///     on every multigrid level, reads the image at ``round(M g)`` for the
    ///     matrix ``M`` of the target's class.
    /// domains : array_like or label, optional
    ///     Domain of each target, picking its training image when `ti` was a
    ///     dict; every domain needs an image.
    /// domain_column : str, optional
    ///     Column of `targets` holding the domains, instead of `domains`.
    /// memory : int or float, optional
    ///     Bytes the run may take, at least 1; default 70 % of the memory
    ///     available now, that the search trees must fit.
    ///
    /// Returns
    /// -------
    /// CategoricalSummary or SimulationSummary
    ///     Probabilities, most likely category and entropy per target for a
    ///     categorical training image; mean and variance per target for a
    ///     continuous one.
    ///
    /// Raises
    /// ------
    /// InvalidInput
    ///     If `targets` is not a regular or masked BlockModel, the search
    ///     trees would not fit in memory (widen `angle_step`, lower
    ///     `template_size`), `soft` is given with a continuous image or is
    ///     not ``(n_targets, k)`` of non-negative values, some row mixing
    ///     numbers and NaN or holding only zeros, or the domains do not match
    ///     the training images.
    #[pyo3(signature = (targets, *, n=100, seed=0, keep=None, soft=None, anisotropy=None, domains=None, domain_column=None, memory=None, device=None, mode="wave", n_paths=1))]
    #[allow(clippy::too_many_arguments)]
    fn simulate(
        &self,
        py: Python,
        targets: &Bound<PyAny>,
        n: usize,
        seed: u64,
        keep: Option<&Bound<PyAny>>,
        soft: Option<&Bound<PyAny>>,
        anisotropy: Option<PyRef<crate::lva::LocalAnisotropy>>,
        domains: Option<&Bound<PyAny>>,
        domain_column: Option<&str>,
        memory: Option<f64>,
        device: Option<&str>,
        mode: &str,
        n_paths: usize,
    ) -> PyResult<Py<PyAny>> {
        let dev = resolve_device(device)?;
        let gpu_mode =
            simulation::SnesimGpuMode::parse(mode).map_err(|e| invalid(e.to_string()))?;
        if n_paths == 0 {
            return Err(invalid("n_paths must be at least 1"));
        }
        let lattice = lattice_of(targets)
            .ok_or_else(|| invalid("SNESIM simulates on a regular or masked BlockModel"))?;
        let keep = keep_arg(keep)?;
        let k = self.core.n_categories();
        if soft.is_some() && self.core.is_continuous() {
            return Err(invalid(
                "soft probabilities need a categorical training image",
            ));
        }
        let soft = soft
            .map(|s| soft_rows(targets, s, lattice.len(), k))
            .transpose()?;
        let domains = domain_arg(targets, domains, domain_column)?;
        let zones = self.zones_of(domains.as_ref(), lattice.len())?;
        let local = anisotropy
            .map(|a| Ok::<_, PyErr>(a.at_targets(&self::targets(targets)?)))
            .transpose()?;
        let gpu_mem = memory.map(|m| m as u64).unwrap_or(0);
        let memory = memory_budget(py, memory)?;
        let local = simulation::SnesimLocal {
            zones: zones.as_deref(),
            anisotropy: local.as_ref(),
        };
        if self.core.is_continuous() {
            if dev == simulation::Device::Gpu {
                return Err(invalid(
                    "device='gpu' does not yet support continuous training images for SNESIM; use device='cpu' or 'auto'",
                ));
            }
            let data = self.data.as_ref().map(|(l, v)| (&l[..], &v[..]));
            let summary = py
                .detach(|| {
                    self.core
                        .simulate_values(&lattice, data, local, n, seed, &keep, memory)
                })
                .map_err(err)?;
            return Ok(Bound::new(py, SimulationSummary::from(summary))?
                .into_any()
                .unbind());
        }
        let codes: Option<Vec<usize>> = self
            .data
            .as_ref()
            .map(|(_, v)| v.iter().map(|&c| c as usize).collect());
        let data = self
            .data
            .as_ref()
            .zip(codes.as_ref())
            .map(|((l, _), c)| (&l[..], &c[..]));
        let gpu_why = self.core.gpu_unsupported();
        let use_gpu = match dev {
            simulation::Device::Cpu => false,
            simulation::Device::Gpu => {
                if let Some(why) = gpu_why {
                    return Err(invalid(format!(
                        "device='gpu' does not yet support {why} for SNESIM; use device='cpu' or 'auto'"
                    )));
                }
                true
            }
            simulation::Device::Auto => gpu_why.is_none() && simulation::gpu_available(),
        };
        if use_gpu {
            let summary = py
                .detach(|| {
                    self.core.simulate_gpu(
                        &lattice,
                        data,
                        soft.as_deref(),
                        local,
                        n,
                        seed,
                        &keep,
                        gpu_mem,
                        gpu_mode,
                        n_paths,
                    )
                })
                .map_err(err)?;
            return Ok(Bound::new(py, CategoricalSummary(summary))?
                .into_any()
                .unbind());
        }
        let summary = py
            .detach(|| {
                self.core.simulate(
                    &lattice,
                    data,
                    soft.as_deref(),
                    local,
                    n,
                    seed,
                    &keep,
                    memory,
                )
            })
            .map_err(err)?;
        Ok(Bound::new(py, CategoricalSummary(summary))?
            .into_any()
            .unbind())
    }

    fn __repr__(&self) -> String {
        let p = self.core.params();
        format!(
            "SNESIM(template_size={}, n_levels={}, categorical={}, fitted={})",
            p.template_size,
            p.n_levels,
            self.categorical(),
            self.data.is_some()
        )
    }
}

impl Snesim {
    /// `values` as hard data: codes of the training image, else any finite
    /// values.
    fn checked(&self, values: Vec<f64>) -> PyResult<Vec<f64>> {
        if self.core.is_continuous() {
            return Ok(values);
        }
        let k = self.core.n_categories();
        match values
            .iter()
            .find(|&&c| !(c >= 0.0 && c.fract() == 0.0 && c < k as f64))
        {
            Some(c) => Err(invalid(format!(
                "category {c} is not in the training image, whose codes are 0 to {}",
                k - 1
            ))),
            None => Ok(values),
        }
    }

    /// The training image of each of `n` targets from their `domains`, when
    /// `ti` was a dict.
    fn zones_of(&self, domains: Option<&Bound<PyAny>>, n: usize) -> PyResult<Option<Vec<usize>>> {
        match (&self.zones, domains) {
            (None, None) => Ok(None),
            (None, Some(_)) => Err(invalid(
                "domains pick a training image per domain; give ti as a dict {domain: (model, column)}",
            )),
            (Some(_), None) => Err(invalid(
                "SNESIM has a training image per domain; give domains or domain_column",
            )),
            (Some(zones), Some(domains)) => {
                let index: std::collections::HashMap<String, usize> = zones
                    .iter()
                    .enumerate()
                    .map(|(i, z)| (z.to_string(), i))
                    .collect();
                labels(domains, Some(n))?
                    .iter()
                    .map(|l| {
                        index.get(&l.to_string()).copied().ok_or_else(|| {
                            let known: Vec<String> = zones.iter().map(|z| z.to_string()).collect();
                            invalid(format!(
                                "domain {l} has no training image; ti has {}",
                                known.join(", ")
                            ))
                        })
                    })
                    .collect::<PyResult<_>>()
                    .map(Some)
            }
        }
    }
}

/// Soft probabilities of `n` targets over `k` categories, from `k` column
/// names of `targets` or an ``(n, k)`` array; `None` for all-NaN rows.
fn soft_rows(
    targets: &Bound<PyAny>,
    soft: &Bound<PyAny>,
    n: usize,
    k: usize,
) -> PyResult<Vec<Option<Vec<f64>>>> {
    let rows = match soft.extract::<Vec<String>>() {
        Ok(names) => {
            if names.len() != k {
                return Err(invalid(format!(
                    "soft names {} columns; give {k}, one per category in code order",
                    names.len()
                )));
            }
            let columns = names
                .iter()
                .map(|name| {
                    let values = floats(&args::named(Some(targets), name, "soft")?, "soft")?;
                    same_length(n, values.len(), "soft")?;
                    Ok(values)
                })
                .collect::<PyResult<Vec<_>>>()?;
            (0..n)
                .map(|i| columns.iter().map(|c| c[i]).collect())
                .collect()
        }
        Err(_) => rows(soft, "soft")?,
    };
    if rows.len() != n || rows.iter().any(|r| r.len() != k) {
        return Err(invalid(format!(
            "soft must have shape ({n}, {k}): one row per target, one column per category"
        )));
    }
    rows.into_iter()
        .enumerate()
        .map(|(i, r)| match r.iter().filter(|p| p.is_nan()).count() {
            0 => Ok(Some(r)),
            m if m == k => Ok(None),
            _ => Err(invalid(format!(
                "soft row {i} has some probabilities missing; give all or none"
            ))),
        })
        .collect()
}

pub fn register_snesim(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<Snesim>()
}

// Image quilting.

/// Image quilting: realizations pasted together from patches of a training
/// image (Efros and Freeman, 2001; Mariethoz and Lefebvre, 2014).
///
/// Overlapping patches cover the targets along a raster path, x fastest,
/// then y, then z. Each patch is drawn at random among the `n_best`
/// positions of the training image that best match what the targets already
/// hold under it: the cells of earlier patches, and the hard data weighted
/// by `data_weight`. It joins the earlier patches along the seam where the
/// two differ least: a minimum-error boundary cut in 2D, a graph cut in 3D
/// (Kwatra et al., 2003). Positions whose patch holds a null of the training
/// image are never pasted. Hard data steer the choice and are never pasted
/// over.
///
/// The mismatch of a cell is 0 or 1 for codes, and the squared difference
/// over the squared value range of the training image for values.
///
/// Two more kinds of data steer the choice when `simulate` is given them.
/// Soft probabilities of each code at the targets add `soft_weight` times the
/// mean of ``1 - P(c)`` over the patch, `c` the code the patch puts in a
/// block. A secondary variable known over both the training image and the
/// targets, such as seismic amplitude, adds `secondary_weight` times the mean
/// squared difference between the two over the patch, over the squared
/// range of the training image's secondary column. A patch that compares
/// many cells has its costs computed by FFT, with the same realizations.
///
/// Parameters
/// ----------
/// ti : BlockModel
///     Regular or masked training image. Patterns are read in cell index
///     space, so its origin, cell size and rotation play no part.
/// column : str
///     The float column of `ti` to copy.
/// patch_size : int or sequence of int, default 40
///     Cells of a patch along x, y and z (one int for all), clamped to the
///     training image and to the targets.
/// overlap : int or sequence of int, optional
///     Cells a patch shares with the one before it along each axis, at most
///     half the patch; by default a sixth of the patch, at least 1.
/// n_best : int, default 10
///     How many of the cheapest positions a patch is drawn from.
/// data_weight : float, default 5.0
///     Weight of the hard data against the overlap in the choice of a patch;
///     0 leaves them out of it.
/// categorical : bool, optional
///     Whether the column holds codes (categories 0 to 254) or continuous
///     values. By default it is categorical when every value is an integer
///     from 0 to 254; set False for integer-valued continuous variables.
/// secondary : str, optional
///     The float column of `ti` holding the secondary variable; `simulate`
///     then needs it at the targets.
/// secondary_weight : float, default 1.0
///     Weight of the secondary variable against the overlap.
/// soft_weight : float, default 1.0
///     Weight of the soft probabilities against the overlap.
///
/// Examples
/// --------
/// >>> grid = bt.BlockModel((0, 0, 0), (1, 1, 1), (100, 100, 1))
/// >>> ti = bt.object_training_image(
/// ...     grid, [{"shape": "channel", "code": 1, "proportion": 0.3, "width": 6}], seed=1
/// ... )
/// >>> targets = bt.BlockModel((0, 0, 0), (1, 1, 1), (80, 80, 1))
/// >>> summary = bt.ImageQuilting(ti, "facies", patch_size=20).simulate(targets, n=10)
#[derive(Serialize, Deserialize)]
#[pyclass(module = "boitata", name = "ImageQuilting")]
pub struct ImageQuilting {
    patch_size: [usize; 3],
    overlap: Option<[usize; 3]>,
    n_best: usize,
    data_weight: f64,
    soft_weight: f64,
    secondary_weight: f64,
    categorical: bool,
    ti_dims: [usize; 3],
    #[serde(skip)]
    ti: Option<simulation::TrainingImage>,
    /// The column the secondary variable was read from.
    secondary: Option<String>,
    #[serde(skip)]
    secondary_ti: Option<simulation::TrainingImage>,
    /// Hard data as locations and values.
    #[serde(default)]
    data: Option<(Vec<Point>, Vec<f64>)>,
}

/// An int for every axis, or three.
fn cells_arg(obj: &Bound<PyAny>, what: &str) -> PyResult<[usize; 3]> {
    if let Ok(n) = obj.extract::<usize>() {
        return Ok([n; 3]);
    }
    obj.extract::<[usize; 3]>()
        .map_err(|_| invalid(format!("{what} must be an int or three ints")))
}

/// Bytes a realization of image quilting takes per grid cell while it is
/// simulated: its values, cell roles, cut labels and seam buffers.
const QUILT_CELL_BYTES: u64 = 64;

impl ImageQuilting {
    fn params(&self) -> simulation::QuiltingParams {
        simulation::QuiltingParams {
            patch_size: self.patch_size,
            overlap: self.overlap,
            n_best: self.n_best,
            data_weight: self.data_weight,
            soft_weight: self.soft_weight,
            secondary_weight: self.secondary_weight,
            memory: simulation::DEFAULT_MEMORY,
        }
    }

    fn ti(&self) -> PyResult<&simulation::TrainingImage> {
        self.ti.as_ref().ok_or_else(|| invalid("no training image"))
    }
}

/// The cells of a training image, null where it has no data.
fn image_cells(image: &simulation::TrainingImage) -> Vec<Option<f64>> {
    match image.values() {
        simulation::TrainingValues::Categorical(codes) => codes
            .iter()
            .map(|&c| (c != simulation::NO_CODE).then_some(f64::from(c)))
            .collect(),
        simulation::TrainingValues::Continuous(values) => values
            .iter()
            .map(|&v| (!v.is_nan()).then_some(f64::from(v)))
            .collect(),
    }
}

impl Tabular for ImageQuilting {
    fn columns(&self) -> Option<Columns> {
        let mut columns = vec![("ti".into(), image_cells(self.ti.as_ref()?))];
        if let Some(secondary) = &self.secondary_ti {
            columns.push(("secondary".into(), image_cells(secondary)));
        }
        Some(columns)
    }

    fn restore(&mut self, columns: Found) -> PyResult<()> {
        let geometry = boitata_core::Geometry {
            origin: [0.0; 3],
            size: [1.0; 3],
            count: self.ti_dims,
            rotation: [0.0; 3],
        };
        let image = |name: &str, categorical: bool| -> PyResult<simulation::TrainingImage> {
            let array =
                std::sync::Arc::new(arrow_array::Float64Array::from(columns.optional(name)?));
            let batch =
                arrow_array::RecordBatch::try_from_iter([(name, array as _)]).map_err(invalid)?;
            let model = boitata_core::BlockModel::regular(geometry, batch).map_err(invalid)?;
            match categorical {
                true => simulation::TrainingImage::categorical(&model, name),
                false => simulation::TrainingImage::continuous(&model, name),
            }
            .map_err(err)
        };
        self.ti = Some(image("ti", self.categorical)?);
        if self.secondary.is_some() {
            self.secondary_ti = Some(image("secondary", false)?);
        }
        Ok(())
    }
}

#[pymethods]
impl ImageQuilting {
    /// Writes the training image as a Parquet column, and parameters and
    /// hard data as JSON in the file metadata; `from_parquet` reads it back.
    fn to_parquet(&self, path: std::path::PathBuf) -> PyResult<()> {
        crate::persist::to_parquet(<Self as pyo3::PyClass>::NAME, self, &path)
    }

    /// Reads `to_parquet` output; raises InvalidInput on another class's file
    /// or a newer format.
    #[staticmethod]
    fn from_parquet(path: std::path::PathBuf) -> PyResult<Self> {
        crate::persist::from_parquet(<Self as pyo3::PyClass>::NAME, &path)
    }

    fn _state(&self) -> PyResult<(String, Option<crate::persist::Columns>)> {
        crate::persist::state(<Self as pyo3::PyClass>::NAME, self)
    }

    fn _meta(&self) -> PyResult<String> {
        crate::persist::meta(<Self as pyo3::PyClass>::NAME, self)
    }

    #[staticmethod]
    fn _from_state(meta: &str, columns: Option<crate::persist::Columns>) -> PyResult<Self> {
        crate::persist::from_state(<Self as pyo3::PyClass>::NAME, meta, columns)
    }

    #[new]
    #[pyo3(signature = (ti, column, *, patch_size=None, overlap=None, n_best=10, data_weight=5.0, categorical=None, secondary=None, secondary_weight=1.0, soft_weight=1.0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python,
        ti: PyRef<PyBlockModel>,
        column: &str,
        patch_size: Option<&Bound<PyAny>>,
        overlap: Option<&Bound<PyAny>>,
        n_best: usize,
        data_weight: f64,
        categorical: Option<bool>,
        secondary: Option<String>,
        secondary_weight: f64,
        soft_weight: f64,
    ) -> PyResult<Self> {
        let patch_size = patch_size.map_or(Ok([40; 3]), |p| cells_arg(p, "patch_size"))?;
        let overlap = overlap.map(|o| cells_arg(o, "overlap")).transpose()?;
        let model = &ti.0;
        let image = py
            .detach(|| match categorical {
                Some(true) => simulation::TrainingImage::categorical(model, column),
                Some(false) => simulation::TrainingImage::continuous(model, column),
                None => simulation::TrainingImage::categorical(model, column)
                    .or_else(|_| simulation::TrainingImage::continuous(model, column)),
            })
            .map_err(err)?;
        let secondary_ti = secondary
            .as_deref()
            .map(|name| py.detach(|| simulation::TrainingImage::continuous(model, name)))
            .transpose()
            .map_err(err)?;
        let quilting = Self {
            patch_size,
            overlap,
            n_best,
            data_weight,
            soft_weight,
            secondary_weight,
            categorical: image.is_categorical(),
            ti_dims: image.dims(),
            ti: Some(image),
            secondary,
            secondary_ti,
            data: None,
        };
        quilting.params().validate().map_err(err)?;
        Ok(quilting)
    }

    /// Whether the training image holds codes rather than continuous values.
    #[getter]
    fn categorical(&self) -> bool {
        self.categorical
    }

    /// Takes hard data, which every realization reproduces. A datum outside
    /// the targets is ignored; of several in one target block the first is
    /// kept.
    ///
    /// Parameters
    /// ----------
    /// coords : array_like, shape (n, 2) or (n, 3), PointSet or BlockModel
    /// values : array_like, shape (n,), or str
    ///     Codes of the training image, or values, or the column of `coords`
    ///     holding them.
    ///
    /// Returns
    /// -------
    /// ImageQuilting
    ///     This simulator.
    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        coords: &Bound<PyAny>,
        values: &Bound<PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let values = finite(&args::column(Some(coords), values, "values")?, "values")?;
        let (locs, keep, _) = located(coords, values.len(), "values", None, None)?;
        let values = pick(&values, &keep);
        let data: Vec<([f64; 3], f64)> = locs
            .iter()
            .zip(&values)
            .map(|(p, &v)| ([p.0, p.1, p.2], v))
            .collect();
        let one = simulation::Lattice::regular(boitata_core::Geometry {
            origin: [0.0; 3],
            size: [1.0; 3],
            count: [1; 3],
            rotation: [0.0; 3],
        });
        simulation::Quilting::new(slf.ti()?, &one, &data, &slf.params()).map_err(err)?;
        slf.data = Some((locs, values));
        Ok(slf)
    }

    /// Summary of `n` realizations, each seeded from `seed` and its index.
    ///
    /// Parameters
    /// ----------
    /// targets : BlockModel
    ///     Regular or masked grid; every block is simulated.
    /// n : int, default 100
    /// seed : int, default 0
    /// keep : bool or sequence of int, optional
    ///     Return all realizations, or these 0-based ones, beside the summary.
    /// soft : sequence of str or array_like, shape (targets, k), optional
    ///     Probability of each code ``0..k`` at every target block, as `k`
    ///     columns of `targets` in code order or an array; a row of nulls
    ///     carries none. Rows are scaled to sum to 1. Categorical training
    ///     images only.
    /// secondary : str or array_like, shape (targets,), optional
    ///     The secondary variable at the targets, as a column of `targets` or
    ///     an array; null where unknown. Needed exactly when the simulator was
    ///     built with `secondary`.
    /// memory : int or float, optional
    ///     Bytes the run may take, at least 1; default 70 % of the memory
    ///     available now. It bounds the realizations simulated at once,
    ///     and costs go by FFT when their buffers fit the rest; a run whose
    ///     single realization does not fit raises InvalidInput. The
    ///     realizations do not depend on it.
    /// device : {"cpu", "gpu", "auto"}, optional
    ///     Execution device (default: `default_device()`, initially ``"cpu"``).
    ///     When ``"gpu"``, patch cost maps (direct scan and 3D FFT) run on GPU
    ///     while seam cuts run on CPU.
    ///
    /// Returns
    /// -------
    /// CategoricalSummary or SimulationSummary
    ///     Categorical for a categorical training image, else continuous.
    #[pyo3(signature = (targets, *, n=100, seed=0, keep=None, soft=None, secondary=None, memory=None, device=None))]
    #[allow(clippy::too_many_arguments)]
    fn simulate(
        &self,
        py: Python,
        targets: &Bound<PyAny>,
        n: usize,
        seed: u64,
        keep: Option<&Bound<PyAny>>,
        soft: Option<&Bound<PyAny>>,
        secondary: Option<&Bound<PyAny>>,
        memory: Option<f64>,
        device: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        let dev = resolve_device(device)?;
        let use_gpu = match dev {
            simulation::Device::Cpu => false,
            simulation::Device::Gpu => true,
            simulation::Device::Auto => simulation::gpu_available(),
        };
        let model = targets
            .cast::<PyBlockModel>()
            .map_err(|_| invalid("targets must be a BlockModel"))?
            .borrow();
        let lattice = simulation::Lattice::from_model(&model.0)
            .ok_or_else(|| invalid("targets must be a regular or masked BlockModel"))?;
        if soft.is_some() && !self.categorical {
            return Err(invalid(
                "soft probabilities need a categorical training image",
            ));
        }
        let soft = soft
            .map(|s| soft_rows(targets, s, lattice.len(), self.ti()?.n_categories()))
            .transpose()?;
        let secondary = match (&self.secondary_ti, secondary) {
            (Some(image), Some(values)) => {
                let values = floats(
                    &args::column(Some(targets), values, "secondary")?,
                    "secondary",
                )?;
                same_length(lattice.len(), values.len(), "secondary")?;
                let values: Vec<Option<f64>> = values
                    .into_iter()
                    .map(|v| (!v.is_nan()).then_some(v))
                    .collect();
                Some((image, values))
            }
            (None, None) => None,
            _ => {
                return Err(invalid(
                    "give secondary both to ImageQuilting, as a column of the training image, \
                     and to simulate, at the targets, or to neither",
                ));
            }
        };
        let data: Vec<([f64; 3], f64)> = self
            .data
            .iter()
            .flat_map(|(locs, values)| locs.iter().zip(values))
            .map(|(p, &v)| ([p.0, p.1, p.2], v))
            .collect();
        let ti = self.ti()?;
        let keep = keep_arg(keep)?;
        let cells = lattice.len();
        let fixed = match self.categorical {
            true => simulation::categorical_bytes(cells, n, ti.n_categories(), &keep),
            false => ContinuousOptions {
                keep: keep.clone(),
                ..Default::default()
            }
            .bytes(cells, n),
        };
        let (budget, each) = (memory_budget(py, memory)?, QUILT_CELL_BYTES * cells as u64);
        let in_flight = simulation::in_flight(fixed, each, budget, n).map_err(err)?;
        let params = simulation::QuiltingParams {
            memory: budget - fixed - each * in_flight as u64,
            ..self.params()
        };
        let quilting = py
            .detach(|| {
                let mut q = simulation::Quilting::new(ti, &lattice, &data, &params)?;
                if let Some(soft) = &soft {
                    q = q.with_soft(soft)?;
                }
                if let Some((image, values)) = &secondary {
                    q = q.with_secondary(image, values)?;
                }
                if use_gpu {
                    q = q.with_gpu()?;
                }
                Ok::<_, simulation::SimError>(q)
            })
            .map_err(err)?;
        let realization = |i: usize| {
            quilting
                .simulate(boitata_core::rng::realization_seed(seed, i as u64))
                .values
        };
        if self.categorical {
            let k = ti.n_categories();
            let summary = py
                .detach(|| {
                    simulation::categorical_bounded(n, k, &keep, in_flight, |i| {
                        Ok(realization(i).into_iter().map(|c| c as usize).collect())
                    })
                })
                .map_err(err)?;
            return Ok(Bound::new(py, CategoricalSummary(summary))?
                .into_any()
                .unbind());
        }
        let options = ContinuousOptions {
            keep,
            ..Default::default()
        };
        let summary = py
            .detach(|| {
                simulation::continuous_bounded(n, &options, in_flight, |i| Ok(realization(i)))
            })
            .map_err(err)?;
        Ok(Bound::new(py, SimulationSummary::from(summary))?
            .into_any()
            .unbind())
    }

    fn __repr__(&self) -> String {
        format!(
            "ImageQuilting(ti={:?}, categorical={}, patch_size={:?}, n_best={}, fitted={})",
            self.ti_dims,
            self.categorical,
            self.patch_size,
            self.n_best,
            self.data.is_some()
        )
    }
}
