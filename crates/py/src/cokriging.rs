use std::collections::HashMap;

use estimation::search::SearchTree;
use estimation::{CoKind, CoSample, Estimate, GaussianSample, Sample, Search as CoreSearch};
use pyo3::prelude::*;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use variogram::{Anisotropy, Coregionalization as CoreCoreg, Variogram as CoreVariogram};

use crate::args::{self, Point, array1, column, distinct, finite, pick, points, same_length};
use crate::estimation::{Search, outputs, sample_columns, samples_from, targets};
use crate::invalid;
use crate::persist::{self, Columns, Found, Tabular};
use crate::transforms::Anamorphosis;
use crate::variogram::{Coregionalization, Variogram};

fn metric(anisotropy: Option<Anisotropy>) -> CoreVariogram {
    CoreVariogram {
        nugget: 0.0,
        structures: vec![],
        anisotropy,
    }
}

fn nearby<T: Clone>(target: &Point, tree: &SearchTree, items: &[T]) -> Option<Vec<T>> {
    let chosen = tree.neighbors(target).ok()?;
    Some(chosen.iter().map(|&i| items[i].clone()).collect())
}

/// Cokriging of `variable` from samples of several variables under a linear
/// model of coregionalization; `means` switches to simple cokriging.
#[derive(Serialize, Deserialize)]
#[pyclass(module = "boitata", name = "Cokriging")]
pub struct Cokriging {
    model: CoreCoreg,
    search: CoreSearch,
    kind: CoKind,
    #[serde(skip)]
    samples: Option<(Vec<Sample>, Vec<CoSample>)>,
    /// Unit of the fitted values.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    unit: Option<String>,
}

#[pymethods]
impl Cokriging {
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
    #[pyo3(signature = (coregionalization, search, *, means=None))]
    fn new(
        coregionalization: PyRef<Coregionalization>,
        search: Search,
        means: Option<Vec<f64>>,
    ) -> PyResult<Self> {
        let model = coregionalization.0.clone();
        let kind = match means {
            Some(m) if m.len() == model.nvar => CoKind::Simple { means: m },
            Some(_) => return Err(invalid("need one mean per variable")),
            None => CoKind::Ordinary,
        };
        Ok(Self {
            model,
            search: search.plain("Cokriging")?,
            kind,
            samples: None,
            unit: None,
        })
    }

    /// `variables` gives each sample's variable index. Samples of one variable
    /// sharing a location keep the first, with a warning naming their `holes`.
    /// `values`, `variables` and `holes` may name columns of `coords`.
    #[pyo3(signature = (coords, values, variables, *, holes=None))]
    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        coords: &Bound<PyAny>,
        values: &Bound<PyAny>,
        variables: &Bound<PyAny>,
        holes: Option<&Bound<PyAny>>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let data = Some(coords);
        slf.unit = crate::units::of(values, Some(coords))?;
        let locs = points(coords)?;
        let values = finite(&column(data, values, "values")?, "values")?;
        same_length(locs.len(), values.len(), "values")?;
        let variables = finite(&column(data, variables, "variables")?, "variables")?;
        if variables.iter().any(|v| v.fract() != 0.0 || *v < 0.0) {
            return Err(invalid("variables must be variable indices"));
        }
        let variables: Vec<usize> = variables.into_iter().map(|v| v as usize).collect();
        same_length(locs.len(), variables.len(), "variables")?;
        if variables.iter().any(|&v| v >= slf.model.nvar) {
            return Err(invalid("variable index out of range"));
        }
        let holes = holes.map(|h| column(data, h, "holes")).transpose()?;
        let holes = args::holes(holes.as_ref(), locs.len())?.map(|h| h.0);
        let mut keep = Vec::new();
        for k in 0..slf.model.nvar {
            let rows: Vec<usize> = (0..locs.len()).filter(|&i| variables[i] == k).collect();
            let labels = holes.as_ref().map(|h| pick(h, &rows));
            let kept = distinct(slf.py(), &pick(&locs, &rows), labels.as_deref())?;
            keep.extend(kept.into_iter().map(|j| rows[j]));
        }
        keep.sort_unstable();
        let (locs, values, variables) = (
            pick(&locs, &keep),
            pick(&values, &keep),
            pick(&variables, &keep),
        );
        let plain = locs
            .iter()
            .zip(&values)
            .map(|(&l, &v)| Sample::new(l, v))
            .collect();
        let co = locs
            .iter()
            .zip(&values)
            .zip(&variables)
            .map(|((&l, &v), &k)| CoSample::new(l, k, v))
            .collect();
        slf.samples = Some((plain, co));
        Ok(slf)
    }

    /// Estimate ``variable`` at ``targets``.
    ///
    /// Parameters
    /// ----------
    /// targets : ArrayLike or PointSet or BlockModel
    ///     Target coordinates (or container carrying them).
    /// variable : int, default 0
    ///     Index of the target variable in the coregionalization model.
    /// return_variance : bool, default False
    ///     If True, return ``(estimates, variances)``.
    /// anisotropy : LocalAnisotropy, optional
    ///     Gives each target its own search ellipsoid and the anisotropy of
    ///     every structure and cross term, taken from the nearest location.
    /// collocated : Mapping[int, ArrayLike or Column], optional
    ///     Maps a variable index to its values at every target (or to the
    ///     column of ``targets`` holding them) for collocated cokriging.
    /// collocated_means : Sequence[float], optional
    ///     One finite mean per variable, required for ordinary cokriging when
    ///     ``collocated`` is given. Performs standardized collocated ordinary
    ///     cokriging: secondary values enter shifted as ``z - m_var + m_target``
    ///     under a single unbiasedness constraint across all weights.
    ///
    /// Returns
    /// -------
    /// ndarray or tuple of ndarray
    ///     Predicted values, or ``(values, variances)`` when
    ///     ``return_variance=True``.
    ///
    /// Raises
    /// ------
    /// InvalidInput
    ///     If the estimator is unfitted, ``variable`` is out of range, or
    ///     ``collocated_means`` is missing or invalid for collocated ordinary
    ///     cokriging.
    #[pyo3(signature = (targets, *, variable=0, return_variance=false, anisotropy=None, collocated=None, collocated_means=None))]
    #[allow(clippy::too_many_arguments)]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        targets: &Bound<'py, PyAny>,
        variable: usize,
        return_variance: bool,
        anisotropy: Option<PyRef<crate::lva::LocalAnisotropy>>,
        collocated: Option<HashMap<usize, Bound<'py, PyAny>>>,
        collocated_means: Option<Vec<f64>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let (plain, co) = self
            .samples
            .as_ref()
            .ok_or_else(|| invalid("Cokriging is not fitted; call fit first"))?;
        if variable >= self.model.nvar {
            return Err(invalid("variable index out of range"));
        }
        let data = targets;
        let targets = targets_of(targets)?;
        let collocated: Vec<(usize, Vec<f64>)> = collocated
            .unwrap_or_default()
            .into_iter()
            .map(|(k, v)| {
                let v = finite(&column(Some(data), &v, "collocated")?, "collocated")?;
                same_length(targets.len(), v.len(), "collocated")?;
                Ok((k, v))
            })
            .collect::<PyResult<_>>()?;
        estimation::check_collocated_means(
            !collocated.is_empty(),
            &self.kind,
            collocated_means.as_deref(),
            self.model.nvar,
        )
        .map_err(invalid)?;
        if self.search.clamps() {
            return Err(invalid(
                "cokriging does not clamp high grades; use mode drop",
            ));
        }
        if let Some(field) = anisotropy {
            let local = field.at_targets(&targets);
            let results = py
                .detach(|| {
                    estimation::lva::cokrige_many_local(
                        &targets,
                        variable,
                        &local,
                        co,
                        &collocated,
                        &self.search,
                        &self.model,
                        &self.kind,
                        collocated_means.as_deref(),
                    )
                })
                .map_err(invalid)?;
            let out = outputs(py, &results, return_variance)?;
            return crate::units::tag_estimates(out, self.unit.as_deref());
        }
        let metric = metric(self.model.anisotropy.clone());
        let tree = SearchTree::new(plain, &self.search, Some(&metric));
        let results: Vec<Option<Estimate>> = py.detach(|| {
            targets
                .par_iter()
                .enumerate()
                .map(|(i, t)| {
                    let here: Vec<(usize, f64)> =
                        collocated.iter().map(|(k, v)| (*k, v[i])).collect();
                    nearby(t, &tree, co).and_then(|near| {
                        estimation::collocated_cokrige(
                            t,
                            variable,
                            &near,
                            &here,
                            &self.model,
                            &self.kind,
                            collocated_means.as_deref(),
                        )
                        .ok()
                    })
                })
                .collect()
        });
        let out = outputs(py, &results, return_variance)?;
        crate::units::tag_estimates(out, self.unit.as_deref())
    }
}

fn targets_of(obj: &Bound<PyAny>) -> PyResult<Vec<Point>> {
    targets(obj)
}

/// Disjunctive kriging: simple kriging of the Hermite factors of the Gaussian
/// transform, giving local grades and proportions above cutoffs.
#[derive(Serialize, Deserialize)]
#[pyclass(module = "boitata", name = "DisjunctiveKriging")]
pub struct Disjunctive {
    engine: estimation::DisjunctiveKriging,
    variogram: CoreVariogram,
    search: CoreSearch,
    order: usize,
    #[serde(skip)]
    samples: Option<(Vec<Sample>, Vec<GaussianSample>)>,
    /// Unit of the fitted values.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    unit: Option<String>,
}

impl Disjunctive {
    fn factors(&self, py: Python, targets: &Bound<PyAny>) -> PyResult<Vec<Option<Vec<f64>>>> {
        let (plain, gauss) = self
            .samples
            .as_ref()
            .ok_or_else(|| invalid("DisjunctiveKriging is not fitted; call fit first"))?;
        let targets = targets_of(targets)?;
        if self.search.clamps() {
            return Err(invalid(
                "disjunctive kriging does not clamp high grades; use mode drop",
            ));
        }
        let metric = metric(self.variogram.anisotropy.clone());
        let tree = SearchTree::new(plain, &self.search, Some(&metric));
        Ok(py.detach(|| {
            targets
                .par_iter()
                .map(|t| {
                    nearby(t, &tree, gauss).and_then(|near| {
                        self.engine
                            .factors(t, &near, &self.variogram, self.order)
                            .ok()
                    })
                })
                .collect()
        }))
    }
}

#[pymethods]
impl Disjunctive {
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

    /// `anamorphosis` is fitted on the raw values; `variogram` is that of the
    /// Gaussian scores.
    #[new]
    #[pyo3(signature = (anamorphosis, variogram, search, *, order=20))]
    fn new(
        anamorphosis: PyRef<Anamorphosis>,
        variogram: Variogram,
        search: Search,
        order: usize,
    ) -> PyResult<Self> {
        Ok(Self {
            engine: estimation::DisjunctiveKriging::new(anamorphosis.inner()?),
            variogram: variogram.0,
            search: search.plain("DisjunctiveKriging")?,
            order,
            samples: None,
            unit: None,
        })
    }

    /// Raw values, or the column of `coords` holding them; they are
    /// Gaussian-transformed with the anamorphosis.
    fn fit<'py>(
        mut slf: PyRefMut<'py, Self>,
        coords: &Bound<PyAny>,
        values: &Bound<PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        slf.unit = crate::units::of(values, Some(coords))?;
        let locs = points(coords)?;
        let values = finite(&column(Some(coords), values, "values")?, "values")?;

        same_length(locs.len(), values.len(), "values")?;
        let keep = distinct(slf.py(), &locs, None)?;
        let (locs, values) = (pick(&locs, &keep), pick(&values, &keep));
        let anam = slf.engine.anamorphosis().clone();
        let plain = locs
            .iter()
            .zip(&values)
            .map(|(&l, &v)| Sample::new(l, v))
            .collect();
        let gauss = locs
            .iter()
            .zip(&values)
            .map(|(&loc, &z)| GaussianSample {
                loc,
                y: anam.forward(z),
            })
            .collect();
        slf.samples = Some((plain, gauss));
        Ok(slf)
    }

    /// Local grade estimates.
    fn predict<'py>(&self, py: Python<'py>, targets: &Bound<PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let grades = self
            .factors(py, targets)?
            .iter()
            .map(|f| f.as_ref().map_or(f64::NAN, |f| self.engine.grade(f)))
            .collect();
        crate::units::tag(array1(py, grades).into_any(), self.unit.as_deref())
    }

    /// Local proportion above `cutoff`.
    fn predict_tonnage<'py>(
        &self,
        py: Python<'py>,
        targets: &Bound<PyAny>,
        cutoff: f64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let t = self
            .factors(py, targets)?
            .iter()
            .map(|f| {
                f.as_ref()
                    .map_or(f64::NAN, |f| self.engine.tonnage(f, cutoff))
            })
            .collect();
        crate::units::tag(array1(py, t).into_any(), Some("ratio"))
    }
}

impl Tabular for Cokriging {
    fn rows(&self) -> Option<usize> {
        self.samples.as_ref().map(|s| s.0.len())
    }

    fn columns(&self) -> Option<Columns> {
        let (plain, co) = self.samples.as_ref()?;
        let mut columns = sample_columns(plain);
        columns.push(persist::column("variable", co.iter().map(|s| s.var as f64)));
        Some(columns)
    }

    fn restore(&mut self, columns: Found) -> PyResult<()> {
        let plain = samples_from(&columns)?;
        let variables = columns.indices("variable")?;
        same_length(plain.len(), variables.len(), "variable")?;
        if variables.iter().any(|&v| v >= self.model.nvar) {
            return Err(invalid("variable index out of range"));
        }
        let co = plain
            .iter()
            .zip(variables)
            .map(|(s, k)| CoSample::new(s.loc, k, s.value))
            .collect();
        self.samples = Some((plain, co));
        Ok(())
    }
}

impl Tabular for Disjunctive {
    fn rows(&self) -> Option<usize> {
        self.samples.as_ref().map(|s| s.0.len())
    }

    fn columns(&self) -> Option<Columns> {
        Some(sample_columns(&self.samples.as_ref()?.0))
    }

    fn restore(&mut self, columns: Found) -> PyResult<()> {
        let plain = samples_from(&columns)?;
        let anam = self.engine.anamorphosis();
        let gauss = plain
            .iter()
            .map(|s| GaussianSample {
                loc: s.loc,
                y: anam.forward(s.value),
            })
            .collect();
        self.samples = Some((plain, gauss));
        Ok(())
    }
}

pub fn register(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<Cokriging>()?;
    m.add_class::<Disjunctive>()?;
    Ok(())
}
