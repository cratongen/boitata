use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyString;

use crate::containers::coords_arg;
use crate::invalid;

pub type Point = (f64, f64, f64);

/// A label: a string, number or boolean.
pub type Label = serde_json::Value;

/// `obj` as a label; integral floats become integers, as `1.0 == 1` in
/// Python. None for None and NaN.
pub fn label(obj: &Bound<PyAny>) -> PyResult<Option<Label>> {
    if obj.is_none() {
        return Ok(None);
    }
    if let Ok(s) = obj.cast::<PyString>() {
        return Ok(Some(Label::String(s.to_str()?.into())));
    }
    if let Ok(b) = obj.extract::<bool>() {
        return Ok(Some(Label::Bool(b)));
    }
    if let Ok(i) = obj.extract::<i64>() {
        return Ok(Some(Label::from(i)));
    }
    match obj.extract::<f64>() {
        Ok(f) if f.fract() == 0.0 && f.abs() < 9e15 => Ok(Some(Label::from(f as i64))),
        Ok(f) if f.is_finite() => Ok(Some(Label::from(f))),
        Ok(f) if f.is_nan() => Ok(None),
        _ => Err(invalid(format!(
            "labels must be strings, finite numbers or booleans, not {obj}"
        ))),
    }
}

/// `label` as text: integers without a decimal point.
pub fn text(obj: &Bound<PyAny>) -> PyResult<Option<String>> {
    Ok(label(obj)?.map(|l| match l {
        Label::String(s) => s,
        l => l.to_string(),
    }))
}

/// Labels of a 1-D sequence as text; nulls, including Arrow's, are None.
pub fn texts(obj: &Bound<PyAny>, what: &str) -> PyResult<Vec<Option<String>>> {
    let obj = match obj.hasattr("to_pylist")? {
        true => obj.call_method0("to_pylist")?,
        false => obj.clone(),
    };
    if obj.is_instance_of::<PyString>() {
        return Err(invalid(format!("{what} must be a sequence of labels")));
    }
    obj.try_iter()
        .map_err(|_| invalid(format!("{what} must be a sequence of labels")))?
        .map(|item| text(&item?))
        .collect()
}

/// The column `name` of `data`: a container, a Table or a mapping.
pub fn named<'py>(
    data: Option<&Bound<'py, PyAny>>,
    name: &str,
    what: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let unnamed = || {
        invalid(format!(
            "{what} names column {name:?}; that needs a container"
        ))
    };
    let data = data.ok_or_else(unnamed)?;
    data.get_item(name).map_err(|e| {
        if !e.is_instance_of::<pyo3::exceptions::PyKeyError>(data.py()) {
            return unnamed();
        }
        crate::table::missing(name, column_names(data).unwrap_or_default())
    })
}

/// The column names of a container, a Table or a mapping.
pub fn column_names(data: &Bound<PyAny>) -> PyResult<Vec<String>> {
    let table = data.getattr("attributes").unwrap_or_else(|_| data.clone());
    table
        .getattr("column_names")
        .or_else(|_| table.call_method0("keys"))
        .and_then(|c| c.try_iter()?.map(|n| n?.extract()).collect())
}

/// `arg`, or the column of `data` it names.
pub fn column<'py>(
    data: Option<&Bound<'py, PyAny>>,
    arg: &Bound<'py, PyAny>,
    what: &str,
) -> PyResult<Bound<'py, PyAny>> {
    match arg.cast::<PyString>() {
        Ok(name) => named(data, name.to_str()?, what),
        Err(_) => Ok(arg.clone()),
    }
}

/// `n` floats: a constant, one per row, or the column of `data` holding them.
pub fn per_row(
    data: Option<&Bound<PyAny>>,
    arg: &Bound<PyAny>,
    n: usize,
    what: &str,
) -> PyResult<Vec<f64>> {
    if let Ok(x) = arg.extract::<f64>() {
        return Ok(vec![x; n]);
    }
    if crate::units::is_quantity(arg) {
        return Ok(vec![crate::units::given(arg, what)?.0; n]);
    }
    let values = floats(&column(data, arg, what)?, what)?;
    same_length(n, values.len(), what)?;
    Ok(values)
}

/// The distinct domain labels and each row's code, from `domains` (labels or
/// one label) or the `domain_column` of `data`; exactly one of the two.
pub fn domain_codes(
    data: Option<&Bound<PyAny>>,
    domains: Option<&Bound<PyAny>>,
    domain_column: Option<&str>,
    n: usize,
) -> PyResult<(Vec<Label>, Vec<u32>)> {
    match (domains, domain_column) {
        (Some(d), None) => crate::estimation::fit_codes(d, n),
        (None, Some(c)) => crate::estimation::fit_codes(&named(data, c, "domain_column")?, n),
        _ => Err(invalid("give one of domains or domain_column")),
    }
}

/// One argument per container: a name looked up in both, or a 2-tuple of
/// names or arrays.
pub fn pair<'py>(
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    arg: &Bound<'py, PyAny>,
    what: &str,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let (x, y) = match arg.is_instance_of::<PyString>() {
        true => (arg.clone(), arg.clone()),
        false => arg
            .extract()
            .map_err(|_| invalid(format!("{what} must be a column name or a pair")))?,
    };
    Ok((column(Some(a), &x, what)?, column(Some(b), &y, what)?))
}

fn asarray<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    obj.py()
        .import("numpy")?
        .call_method1("asarray", (obj, "float64"))
}

/// 1-D array-like of floats.
pub fn floats(obj: &Bound<PyAny>, what: &str) -> PyResult<Vec<f64>> {
    if let Ok(array) = obj.extract::<PyReadonlyArray1<f64>>() {
        if let Ok(slice) = array.as_slice() {
            return Ok(slice.to_vec());
        }
        return Ok(array.as_array().to_vec());
    }
    let array: PyReadonlyArray1<f64> = asarray(obj)?
        .extract()
        .map_err(|_| invalid(format!("{what} must be a 1-D numeric array")))?;
    if let Ok(slice) = array.as_slice() {
        return Ok(slice.to_vec());
    }
    Ok(array.as_array().to_vec())
}

/// 1-D finite floats, e.g. sample values.
pub fn finite(obj: &Bound<PyAny>, what: &str) -> PyResult<Vec<f64>> {
    let values = floats(obj, what)?;
    if values.iter().any(|v| !v.is_finite()) {
        return Err(invalid(format!(
            "{what} must be finite; drop missing values first"
        )));
    }
    Ok(values)
}

pub fn optional_finite(obj: Option<&Bound<PyAny>>, what: &str) -> PyResult<Option<Vec<f64>>> {
    obj.map(|o| finite(o, what)).transpose()
}

/// 1-D array-like of booleans, e.g. a below-detection flag column.
pub fn bools(obj: &Bound<PyAny>, what: &str) -> PyResult<Vec<bool>> {
    if let Ok(array) = obj.extract::<PyReadonlyArray1<bool>>() {
        if let Ok(slice) = array.as_slice() {
            return Ok(slice.to_vec());
        }
        return Ok(array.as_array().to_vec());
    }
    let array: PyReadonlyArray1<bool> = obj
        .py()
        .import("numpy")?
        .call_method1("asarray", (obj, "bool"))?
        .extract()
        .map_err(|_| invalid(format!("{what} must be a 1-D boolean array")))?;
    if let Ok(slice) = array.as_slice() {
        return Ok(slice.to_vec());
    }
    Ok(array.as_array().to_vec())
}

/// `(n, 2)` or `(n, 3)` coordinates as tuples.
pub fn points(obj: &Bound<PyAny>) -> PyResult<Vec<Point>> {
    Ok(coords_arg(obj)?
        .into_iter()
        .map(|[x, y, z]| (x, y, z))
        .collect())
}

pub fn same_length(n: usize, m: usize, what: &str) -> PyResult<()> {
    if n == m {
        Ok(())
    } else {
        Err(invalid(format!("{what}: expected {n} values, got {m}")))
    }
}

/// `(n, d)` array-like, or a Table of numeric columns, as rows.
pub fn rows(obj: &Bound<PyAny>, what: &str) -> PyResult<Vec<Vec<f64>>> {
    if let Ok(t) = obj.cast::<crate::table::Table>() {
        let batch = &t.get().0;
        let columns: Vec<Vec<f64>> = crate::table::names(batch)
            .iter()
            .map(|n| crate::table::floats(batch, n))
            .collect::<PyResult<_>>()?;
        return Ok((0..batch.num_rows())
            .map(|i| columns.iter().map(|c| c[i]).collect())
            .collect());
    }
    let array: PyReadonlyArray2<f64> = match obj.extract::<PyReadonlyArray2<f64>>() {
        Ok(a) => a,
        Err(_) => asarray(obj)?
            .extract()
            .map_err(|_| invalid(format!("{what} must be a 2-D numeric array")))?,
    };
    Ok(array
        .as_array()
        .rows()
        .into_iter()
        .map(|r| r.to_vec())
        .collect())
}

pub fn array1<'py>(py: Python<'py>, values: Vec<f64>) -> Bound<'py, PyArray1<f64>> {
    PyArray1::from_vec(py, values)
}

pub fn array2<'py>(py: Python<'py>, rows: &[Vec<f64>]) -> Bound<'py, PyArray2<f64>> {
    let cols = rows.first().map_or(0, Vec::len);
    Array2::from_shape_vec((rows.len(), cols), rows.concat())
        .expect("rectangular rows")
        .into_pyarray(py)
}

pub fn points_array<'py>(py: Python<'py>, points: &[Point]) -> Bound<'py, PyArray2<f64>> {
    let rows: Vec<Vec<f64>> = points.iter().map(|p| vec![p.0, p.1, p.2]).collect();
    array2(py, &rows)
}

pub fn triple(values: Vec<f64>, fill: f64, what: &str) -> PyResult<Point> {
    match values[..] {
        [x, y] => Ok((x, y, fill)),
        [x, y, z] => Ok((x, y, z)),
        _ => Err(invalid(format!("{what} needs 2 or 3 values"))),
    }
}

/// Labels of `n` rows as text, as `texts`; None for None and NaN.
pub fn row_labels(obj: &Bound<PyAny>, n: usize, what: &str) -> PyResult<Vec<Option<String>>> {
    let obj = match obj.hasattr("to_pylist")? {
        true => obj.clone(),
        false => obj
            .py()
            .import("numpy")?
            .call_method1("asarray", (obj,))?
            .call_method0("tolist")?,
    };
    let labels = texts(&obj, what).map_err(|_| {
        invalid(format!(
            "{what} must be a 1-D sequence of labels: strings, finite numbers or booleans, \
                 None or NaN for none"
        ))
    })?;
    same_length(n, labels.len(), what)?;
    Ok(labels)
}

/// Codes for `Sample::hole`: one per distinct label, and a fresh one for each
/// unlabelled row, so that it counts as its own hole.
pub fn hole_ids(labels: &[Option<String>]) -> Vec<u32> {
    let mut codes = std::collections::HashMap::new();
    let mut next = 0;
    let mut fresh = || {
        next += 1;
        next - 1
    };
    labels
        .iter()
        .map(|l| match l {
            Some(l) => *codes.entry(l).or_insert_with(&mut fresh),
            None => fresh(),
        })
        .collect()
}

/// Hole labels as text plus integer codes for `Sample::hole`; ints or strings.
pub fn holes(
    obj: Option<&Bound<PyAny>>,
    n: usize,
) -> PyResult<Option<(Vec<Option<String>>, Vec<u32>)>> {
    let Some(obj) = obj else { return Ok(None) };
    let labels = row_labels(obj, n, "holes")?;
    let ids = hole_ids(&labels);
    Ok(Some((labels, ids)))
}

/// Rows to keep so that no two samples share a location: the first of each
/// group. Dropped groups are reported in a `UserWarning` naming their holes
/// (or rows when `holes` is `None`).
pub fn distinct(
    py: Python,
    locs: &[Point],
    holes: Option<&[Option<String>]>,
) -> PyResult<Vec<usize>> {
    distinct_in(py, locs, holes, None)
}

/// As [`distinct`], with locations shared only within each of the `domains`
/// codes, one per row.
pub fn distinct_in(
    py: Python,
    locs: &[Point],
    holes: Option<&[Option<String>]>,
    domains: Option<&[u32]>,
) -> PyResult<Vec<usize>> {
    let shared = |rows: &[usize]| -> PyResult<Vec<Vec<usize>>> {
        let coords: Vec<[f64; 3]> = rows.iter().map(|&i| locs[i].into()).collect();
        let groups = eda::duplicates(&coords, 0.0).map_err(invalid)?;
        Ok(groups.into_iter().map(|g| pick(rows, &g)).collect())
    };
    let mut rows: std::collections::BTreeMap<u32, Vec<usize>> = Default::default();
    for i in 0..locs.len() {
        rows.entry(domains.map_or(0, |d| d[i])).or_default().push(i);
    }
    let mut groups = vec![];
    for rows in rows.values() {
        groups.extend(shared(rows)?);
    }
    groups.sort_by_key(|g| g[0]);
    if groups.is_empty() {
        return Ok((0..locs.len()).collect());
    }
    let mut dropped = vec![false; locs.len()];
    let mut lines = Vec::new();
    for g in &groups {
        g[1..].iter().for_each(|&i| dropped[i] = true);
        let tagged = holes.and_then(|h| {
            g.iter()
                .map(|&i| h[i].as_deref())
                .collect::<Option<Vec<_>>>()
        });
        let who = match tagged {
            Some(h) => format!("holes {}", h.join(", ")),
            None => format!(
                "rows {}",
                g.iter()
                    .map(|i| i.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        };
        let (x, y, z) = locs[g[0]];
        lines.push(format!("{who} at ({x}, {y}, {z})"));
    }
    let more = lines.len().saturating_sub(20);
    lines.truncate(20);
    if more > 0 {
        lines.push(format!("and {more} more"));
    }
    let message = format!(
        "{} locations hold several samples; kept the first of each: {}",
        groups.len(),
        lines.join("; ")
    );
    crate::warn(py, message)?;
    Ok((0..locs.len()).filter(|&i| !dropped[i]).collect())
}

pub fn pick<T: Clone>(items: &[T], rows: &[usize]) -> Vec<T> {
    rows.iter().map(|&i| items[i].clone()).collect()
}
