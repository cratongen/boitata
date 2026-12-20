//! Geostatistical simulation.
//!
//! Modules:
//! - [`sgs`]  — Sequential Gaussian Simulation (continuous variables)
//! - [`dss`]  — Direct Sequential Simulation (continuous variables, data units)
//! - [`sis`]  — Sequential Indicator Simulation (categorical facies)
//! - [`training_image`] — block model columns as training images
//! - [`objects`] — object-based training images: channels and ellipsoids
//! - [`consistency`] — consistency of a training image with the hard data
//! - [`multivariate`] — several correlated variables through independent factors
//! - [`trend`] — a continuous variable whose distribution follows a trend
//! - [`correct`] — correction of realizations to a target distribution
//! - [`post`] — uncertainty summaries streamed over realizations, at node or
//!   block support, and localization of block realizations within panels
//!
//! Realizations are conditional and reproducible given a seed.

pub mod clean;
mod conditioning;
pub mod consistency;
pub mod correct;
pub mod dss;
pub mod error;
pub mod gibbs;
pub mod gpu;
pub mod lattice;
pub mod multivariate;
pub mod objects;
pub mod pgs;
pub mod post;
mod schedule;
pub mod select;
pub mod sgs;
pub mod shared;
pub mod sis;
pub mod training_image;
pub mod trend;
pub mod turning_bands;

pub use consistency::{Consistency, ConsistencyParams, consistency};
pub use correct::{Empirical, correct_distribution};
pub use dss::{Dss, DssRealization, DssSecondary, SharedValues, dss_in};
pub use error::{Result, SimError};
pub use gibbs::{GibbsParams, gibbs};
pub use gpu::{
    Device, GpuInfo, SnesimGpuMode, default_device, gpu_available, gpu_info,
    multivariate_gpu_summary, pgs_gpu_summary, set_default_device, sgs_shared_gpu_summary,
    sis_shared_gpu_summary, turning_bands_gpu_summary,
};
pub use lattice::{Lattice, Template, default_levels, multigrid_path};
pub use multivariate::{
    Decorrelation, NodeTrends, condition_variables, factor_seed, multivariate,
    multivariate_batched, multivariate_bounded,
};
pub use objects::{ObjectSet, Param, Shape, object_training_image};
pub use pgs::{
    Hierarchy, PgsParams, Region, TruncationRule, fit_latent, plurigaussian, plurigaussian_local,
};
pub use post::{
    BlockSupport, CategoricalSummary, ContinuousOptions, ContinuousSummary, Keep, Window,
    categorical, categorical_bounded, categorical_bytes, categorical_in_batches, continuous,
    continuous_batched, continuous_bounded, continuous_in_batches, continuous_in_parts,
    continuous_many, continuous_many_batched, continuous_many_bounded, in_flight, localize,
    quantile_sorted,
};
pub use select::select_realizations;
pub use sgs::{
    Domains, Realization, Secondary, SgsParams, Transform, Transforms, Trend, cosgs, sgs, sgs_in,
    sgs_passes,
};
pub use shared::{
    Collocated, SharedBatch, SharedSgs, sgs_shared, shared_batch, shared_unsupported,
};
pub use sis::{CategoricalRealization, SharedCategories, SisParams, sis, sis_shared};
pub use training_image::{NO_CODE, TrainingImage, TrainingValues, unify};
pub use trend::TrendConditioning;
pub use turning_bands::{
    Bands, DEFAULT_MEMORY, GlobalSummary, TurningBandsEnsemble, TurningBandsParams, band_bytes,
    bounds, conditional_gaussian_field, turning_bands, turning_bands_in, turning_bands_to_parquet,
};

#[doc(hidden)]
pub use schedule::realizations;

pub mod snesim;
pub use snesim::{Snesim, SnesimLocal, SnesimParams};

/// Hole of each of `n` data, for `Search::max_per_hole`; all `None` without
/// `holes`.
pub(crate) fn holes(holes: Option<&[u32]>, n: usize) -> Result<Vec<Option<u32>>> {
    match holes {
        None => Ok(vec![None; n]),
        Some(h) if h.len() == n => Ok(h.iter().copied().map(Some).collect()),
        Some(_) => Err(SimError::InvalidParameters("one hole per datum".into())),
    }
}

// Image quilting.
pub mod fft;
pub mod quilting;
pub mod seam;
pub use fft::{Correlator, CostFft, CostScratch};
pub use quilting::{Quilt, Quilting, QuiltingParams, Term, cost_map};
pub use seam::{CutGraph, Side, path_cut, path_seam, surface_cut};
