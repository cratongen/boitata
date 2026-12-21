//! Spatial containers, rotations and geometry shared across boitatá.

mod block_model;
mod categories;
pub mod crs;
mod error;
mod local_grid;
mod mesh;
pub mod nonfinite;
mod points;
mod polylines;
pub mod rng;
mod rotation;
mod section;
pub mod units;

pub use arrow_array::RecordBatch;
pub use block_model::{BlockModel, Geometry, Layout, Reprojected};
pub use categories::Categories;
pub use error::{Error, Result};
pub use local_grid::LocalGrid;
pub use mesh::{Mesh, MeshProblem, MeshProblemKind, MeshReport, MeshSummary, signed_solid_angle};
pub use points::PointSet;
pub use polylines::Polylines;
pub use rotation::{angles_from_axes, block_frame, rotation_matrix};

/// `(min, max)` corners of `points`, `None` without any.
fn bounds(points: impl IntoIterator<Item = [f64; 3]>) -> Option<([f64; 3], [f64; 3])> {
    let mut points = points.into_iter();
    let first = points.next()?;
    Some(points.fold((first, first), |(lo, hi), p| {
        (
            [0, 1, 2].map(|a| lo[a].min(p[a])),
            [0, 1, 2].map(|a| hi[a].max(p[a])),
        )
    }))
}

fn check_rows(expected: usize, table: &RecordBatch) -> Result<()> {
    if table.num_rows() == expected {
        Ok(())
    } else {
        Err(Error::Length {
            expected,
            found: table.num_rows(),
        })
    }
}

macro_rules! impl_coord_transforms {
    ($ty:ty, $field:ident) => {
        impl $ty {
            /// Converts coordinates to `unit`, which becomes the length unit;
            /// `crs` names their CRS, required when they had one.
            pub fn to_length_unit(&self, unit: &str, crs: Option<String>) -> Result<Self> {
                let (k, crs) = crate::units::rescale(
                    self.length_unit.as_deref(),
                    self.crs.as_deref(),
                    unit,
                    crs,
                )?;
                let mut out = self.clone();
                out.$field.iter_mut().flatten().for_each(|v| *v *= k);
                out.crs = crs;
                out.length_unit = Some(unit.into());
                Ok(out)
            }

            pub(crate) fn map_coords(&self, f: impl Fn([f64; 3]) -> [f64; 3]) -> Self {
                let mut out = self.clone();
                out.$field.iter_mut().for_each(|q| *q = f(*q));
                out
            }

            /// Reprojects coordinates to `target`, an EPSG CRS (see [`crate::crs`]).
            pub fn to_crs(&self, target: &str) -> Result<Self> {
                let mut out = self.clone();
                let (crs, unit) = crate::crs::reproject(
                    self.crs.as_deref(),
                    self.length_unit.as_deref(),
                    target,
                    &mut out.$field,
                )?;
                out.crs = Some(crs);
                out.length_unit = unit;
                Ok(out)
            }
        }
    };
}
pub(crate) use impl_coord_transforms;

/// `table` with the column `name` added or replaced by `column`.
pub fn set_column(
    table: &RecordBatch,
    name: &str,
    column: arrow_array::ArrayRef,
) -> Result<RecordBatch> {
    check_rows(column.len(), table)?;
    let schema = table.schema();
    let mut fields: Vec<_> = schema.fields().iter().cloned().collect();
    let mut columns = table.columns().to_vec();
    let field = std::sync::Arc::new(arrow_schema::Field::new(
        name,
        column.data_type().clone(),
        true,
    ));
    match schema.index_of(name) {
        Ok(i) => {
            fields[i] = field;
            columns[i] = column;
        }
        Err(_) => {
            fields.push(field);
            columns.push(column);
        }
    }
    let options = arrow_array::RecordBatchOptions::new().with_row_count(Some(table.num_rows()));
    Ok(RecordBatch::try_new_with_options(
        std::sync::Arc::new(arrow_schema::Schema::new_with_metadata(
            fields,
            schema.metadata().clone(),
        )),
        columns,
        &options,
    )?)
}
