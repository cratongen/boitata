use estimation::{IndicatorSummary as CoreSummary, Multigaussian, Sample, Search as CoreSearch};
use pyo3::prelude::*;
use serde::{Deserialize, Serialize};

use crate::args::array1;
use crate::categorical::by_target;
use crate::estimation::searches;
use crate::indicator::{
    IndicatorSummary, block_discretization, fit_weighted_samples, impl_weighted_samples,
};
use crate::invalid;
use crate::persist::{Columns, Found, Tabular};
use crate::variogram::Variogram;

/// Multigaussian kriging: the values take a normal-score transform, the
/// scores are simple-kriged about 0, and the Gaussian distribution of the
/// score at each target, with the kriged mean and variance, is
/// back-transformed into data units.
///
/// Parameters
/// ----------
/// variogram : Variogram
///     Variogram of the normal scores, with a sill near 1.
/// search : Search or sequence of Search
///     A sequence is searched in passes, each filling the targets the
///     previous left unestimated.
/// tails : tuple of float, optional
///     Lower and upper bounds of the back-transform, widened to cover the
///     data; the data minimum and maximum by default.
#[derive(Serialize, Deserialize)]
#[pyclass(module = "boitata", name = "MultigaussianKriging")]
pub struct MultigaussianKriging {
    model: Multigaussian,
    search: Vec<CoreSearch>,
    #[serde(skip)]
    samples: Option<(Vec<Sample>, Option<Vec<f64>>)>,
    /// Unit of the fitted values.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    unit: Option<String>,
}

crate::tabular_pymethods! {
impl MultigaussianKriging {
    #[new]
    #[pyo3(signature = (variogram, search, *, tails=None))]
    fn new(
        variogram: PyRef<Variogram>,
        search: &Bound<PyAny>,
        tails: Option<(f64, f64)>,
    ) -> PyResult<Self> {
        let model = Multigaussian {
            variogram: variogram.0.clone(),
            tails,
        };
        model.validate().map_err(invalid)?;
        Ok(Self {
            model,
            search: searches(search)?
                .into_iter()
                .map(|s| s.plain("MultigaussianKriging"))
                .collect::<PyResult<_>>()?,
            samples: None,
            unit: None,
        })
    }

    /// Stores the samples. Samples sharing a location keep the first one, with
    /// a warning naming their holes.
    ///
    /// Parameters
    /// ----------
    /// coords : array_like, PointSet or BlockModel
    /// values : array_like or str
    ///     A value per sample, or the column of `coords` holding them; so for
    ///     `weights` and `holes`.
    /// weights : array_like or str, optional
    ///     Declustering weights for the normal-score transform.
    /// holes : array_like or str, optional
    ///     Drill-hole ids or names, for `max_per_hole`.
    /// despike : bool
    ///     Break ties in the values first, as `despike` does with its
    ///     defaults, so tied samples get distinct scores; tied samples share
    ///     their mean score otherwise.
    #[pyo3(signature = (coords, values, *, weights=None, holes=None, despike=false))]
    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        coords: &Bound<PyAny>,
        values: &Bound<PyAny>,
        weights: Option<&Bound<PyAny>>,
        holes: Option<&Bound<PyAny>>,
        despike: bool,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let (unit, samples, weights) =
            fit_weighted_samples(slf.py(), coords, values, weights, holes, despike)?;
        slf.unit = unit;
        slf.samples = Some((samples, weights));
        Ok(slf)
    }

    /// Conditional distribution at each target.
    ///
    /// Parameters
    /// ----------
    /// targets : array_like, PointSet or BlockModel
    /// cutoffs : sequence of float
    ///     For ``probability_above`` and ``mean_above``.
    /// quantiles : sequence of float
    ///     Probabilities in [0, 1], for ``quantile_values``.
    /// discretization : tuple of int, optional
    ///     Points per axis of each block of a BlockModel `targets`: the
    ///     distributions at the points are averaged, giving the distribution
    ///     of the point values within the block rather than at its centroid.
    /// diagnostics : bool
    ///     Fill ``IndicatorSummary.diagnostics``.
    ///
    /// Returns
    /// -------
    /// IndicatorSummary
    ///     No thresholds; ``correction`` is 0. NaN where the search found too
    ///     few samples.
    #[pyo3(signature = (targets, *, cutoffs=None, quantiles=vec![], discretization=None, diagnostics=false))]
    fn predict(
        &self,
        py: Python,
        targets: &Bound<PyAny>,
        cutoffs: Option<&Bound<PyAny>>,
        quantiles: Vec<f64>,
        discretization: Option<(usize, usize, usize)>,
        diagnostics: bool,
    ) -> PyResult<IndicatorSummary> {
        let cutoffs = cutoffs
            .map(|c| crate::units::values(c, self.unit.as_deref(), "cutoffs"))
            .transpose()?
            .unwrap_or_default();
        let (samples, weights) = self.fitted()?;
        let block = block_discretization(targets, discretization)?;
        let targets = crate::estimation::leveled(targets, samples.iter().map(|s| s.loc))?;
        py.detach(|| {
            self.model.predict(
                samples,
                weights.as_deref(),
                &targets,
                block.as_deref(),
                &self.search,
                &cutoffs,
                &quantiles,
            )
        })
        .map(|s| {
            IndicatorSummary(
                CoreSummary {
                    diagnostics: s.diagnostics.filter(|_| diagnostics),
                    ..s
                },
                self.unit.clone(),
            )
        })
        .map_err(invalid)
    }

    /// Re-estimates each sample's distribution from the others, through the
    /// same search passes, with the transform of all samples.
    ///
    /// Parameters
    /// ----------
    /// folds : int, optional
    ///     Leave-one-out when None; otherwise k-fold, each sample estimated
    ///     without the samples of its fold. Samples fitted with `holes` keep
    ///     their holes whole: the ``j``-th of the sorted hole ids goes to fold
    ///     ``j % folds``, an untagged sample ``i`` to fold ``i % folds``.
    ///
    /// Returns
    /// -------
    /// IndicatorCrossValidation
    ///     Without thresholds.
    #[pyo3(signature = (*, folds=None))]
    fn cross_validate<'py>(
        &self,
        py: Python<'py>,
        folds: Option<usize>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let (samples, weights) = self.fitted()?;
        let (s, pit) = py
            .detach(|| {
                self.model
                    .cross_validate(samples, weights.as_deref(), &self.search, folds)
            })
            .map_err(invalid)?;
        let actual = samples.iter().map(|s| s.value).collect();
        py.import("boitata.estimation")?
            .getattr("IndicatorCrossValidation")?
            .call1((
                array1(py, actual),
                array1(py, s.mean),
                array1(py, s.variance),
                Vec::<f64>::new(),
                by_target(py, &[], samples.len()),
                array1(py, pit),
            ))
    }





}
}

impl_weighted_samples!(MultigaussianKriging, "MultigaussianKriging");

pub fn register(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<MultigaussianKriging>()
}
