"""Estimators: `fit` on samples, `predict` at targets (arrays, PointSet or BlockModel)."""

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from boitata._boitata import (
    Declustering,
    Search,
    Table,
    Variogram,
    _conversion,
    _Estimator,
    _quantity,
    _same_crs,
)
from boitata._columns import column
from boitata._units import squared, tag, unit_of
from boitata.errors import InvalidInput

__all__ = [
    "BayesianKriging",
    "BlockKriging",
    "CategoricalCrossValidation",
    "CrossValidation",
    "ExternalDriftKriging",
    "FactorialKriging",
    "IndicatorCrossValidation",
    "IndicatorKriging",
    "InverseDistance",
    "LocalLeastSquares",
    "MovingAverage",
    "MovingMedian",
    "NearestNeighbor",
    "OrdinaryKriging",
    "SimpleKriging",
    "UniversalKriging",
    "calibrate_search",
    "classify",
    "global_bias",
    "weight_declustering",
]

Searches = Search | Sequence[Search]


def _parameters_unit(search, variogram_unit):
    """The length unit the searches and the variogram declare; they must agree."""
    searches = search if isinstance(search, list | tuple) else [search]
    units = {u for u in [*(s.length_unit for s in searches), variogram_unit] if u}
    if len(units) > 1:
        raise InvalidInput(
            f"the variogram and search lengths are in {' and '.join(sorted(units))}; give them one"
        )
    return units.pop() if units else None


def _undeclared(search, variogram):
    """What, of the searches and the variogram, declares no length unit."""
    searches = search if isinstance(search, list | tuple) else [search]
    out = ["a search"] if any(s.length_unit is None for s in searches) else []
    return out + (["the variogram"] if variogram is not None and variogram.length_unit is None else [])


def _crs(obj):
    """The CRS a container declares, or None."""
    crs = getattr(obj, "crs", None)
    return crs if isinstance(crs, str) else None


def _moved(coords, unit, data_unit):
    """`coords`, a container or an array in `data_unit`, in `unit` instead; as is when either is unknown."""
    if unit is None or data_unit is None or unit == data_unit:
        return coords
    if hasattr(coords, "to_length_unit"):
        return coords.to_length_unit(unit, crs=coords.crs)
    return np.asarray(coords, dtype=float) * _conversion(data_unit, unit)


def _costs(budget, cost_per_meter, length_unit):
    """`budget` and `cost_per_meter` as numbers, texts such as ``"2 MUSD"`` and ``"120 USD/m"`` converted so a hole
    costs its length times `cost_per_meter` in the unit of `budget`."""
    cost = length_unit
    if isinstance(cost_per_meter, str):
        cost_per_meter, unit = _quantity(cost_per_meter)
        if length_unit is None:
            raise InvalidInput(f"cost_per_meter is in {unit}; give the candidates a length_unit")
        cost = f"({unit})*({length_unit})"
    elif cost_per_meter is not None:
        cost = None
    if isinstance(budget, str):
        budget, unit = _quantity(budget)
        if cost is None:
            raise InvalidInput(
                f"budget is in {unit}, but the cost of a hole has no unit; give cost_per_meter one"
            )
        budget *= _conversion(unit, cost)
    return budget, cost_per_meter


def _labelled(table, units):
    """`table` with the `units` that are known; a unit not understood stays off."""
    known = {k: v for k, v in units.items() if v is not None and k in table.column_names}
    try:
        return table.with_units(known)
    except InvalidInput:
        return table


@dataclass(frozen=True)
class CrossValidation:
    """Cross-validation results; NaN where a sample had too few neighbors."""

    actual: np.ndarray
    estimate: np.ndarray
    variance: np.ndarray

    @property
    def error(self) -> np.ndarray:
        return self.estimate - self.actual

    @property
    def mean_error(self) -> float:
        return float(np.nanmean(self.error))

    @property
    def rmse(self) -> float:
        return float(np.sqrt(np.nanmean(self.error**2)))

    @property
    def correlation(self) -> float:
        ok = ~np.isnan(self.estimate)
        return float(np.corrcoef(self.actual[ok], self.estimate[ok])[0, 1])

    @property
    def slope(self) -> float:
        """Slope of the regression of actual on estimated values; below 1 means conditional bias."""
        ok = ~np.isnan(self.estimate)
        return float(np.polyfit(self.estimate[ok], self.actual[ok], 1)[0])

    @property
    def standardized_squared_error(self) -> float:
        """Mean of error² / variance; near 1 when the kriging variance is calibrated."""
        return float(np.nanmean(self.error**2 / self.variance))


@dataclass(frozen=True)
class IndicatorCrossValidation(CrossValidation):
    """Cross-validation of multiple indicator kriging: `estimate` is the E-type mean, `variance` the conditional
    variance, `cdf` the ``(samples, thresholds)`` corrected probabilities and `pit` ``F*(actual)``, the probability of
    the sample's own distribution not exceeding its value; NaN where a sample had too few neighbors."""

    thresholds: list[float]
    cdf: np.ndarray
    pit: np.ndarray

    @property
    def brier(self) -> np.ndarray:
        """Mean squared difference between each threshold's probability and indicator; 0 is perfect."""
        indicator = self.actual[:, None] <= np.asarray(self.thresholds)
        return np.nanmean((self.cdf - indicator) ** 2, axis=0)

    def accuracy(self, p):
        """Fraction of samples inside their symmetric `p`-probability interval; `p` or above when accurate.

        Parameters
        ----------
        p : float or array_like
            Probabilities in [0, 1].
        """
        pit = self.pit[~np.isnan(self.pit)]
        half = np.asarray(p, dtype=float)[..., None] / 2
        return np.mean(np.abs(pit - 0.5) <= half, axis=-1)

    @property
    def goodness(self) -> float:
        """Goodness statistic, 1 - ∫ (3a(p) - 2)(accuracy(p) - p) dp with a(p) = 1 where accurate; 1 is perfect,
        and an interval too narrow costs twice one too wide."""
        p = (np.arange(100) + 0.5) / 100
        excess = self.accuracy(p) - p
        return float(1 - np.mean(np.where(excess >= 0, 1, -2) * excess))


@dataclass(frozen=True)
class CategoricalCrossValidation:
    """Cross-validation of categorical indicator kriging: `actual` holds the category codes, `probabilities` the
    ``(samples, categories)`` corrected probabilities and `names` the categories; NaN where a sample had too few
    neighbors."""

    actual: np.ndarray
    probabilities: np.ndarray
    names: list[str]

    @property
    def most_likely(self) -> np.ndarray:
        """Code of the most probable category, ties to the lowest; NaN where unestimated."""
        ok = ~np.isnan(self.probabilities).any(axis=1)
        return np.where(ok, np.argmax(np.nan_to_num(self.probabilities, nan=-1.0), axis=1), np.nan)

    @property
    def brier(self) -> np.ndarray:
        """Mean squared difference between each category's probability and indicator; 0 is perfect."""
        indicator = self.actual[:, None] == np.arange(len(self.names))
        return np.nanmean((self.probabilities - indicator) ** 2, axis=0)


class _Base:
    # Unit of the estimates when it is not the unit of the values, as for probabilities.
    _estimate_unit = None

    def __init__(self, method: str, search: Searches, variogram: Variogram | None = None, **options):
        self._engine = _Estimator(method, search, variogram, **options)
        self._search = search
        self._variogram_unit = getattr(variogram, "length_unit", None)
        self._length_unit = _parameters_unit(search, self._variogram_unit)
        self._undeclared = _undeclared(search, variogram)

    @property
    def unit(self) -> str | None:
        """Unit of the estimates: that of the fitted values, ``ratio`` for probabilities; None if unknown."""
        values = getattr(self, "_unit", None)
        return values if values is None or self._estimate_unit is None else self._estimate_unit

    def fit(self, coords, values, *, holes=None, error_variance=None, domains=None, domain_column=None):
        """Stores the samples. Samples sharing a location keep the first one, with a warning naming their holes.

        Parameters
        ----------
        coords : array_like, PointSet or BlockModel
            Sample locations, ``(n, 2)`` or ``(n, 3)``, or a container whose columns `values`, `holes`,
            `error_variance` and `domain_column` may name.
        values : array_like or str
            Sample values, or their column in `coords`; their unit, if any, becomes the unit of the estimates.
        holes : array_like or str, optional
            Drill-hole ids or names, for `max_per_hole` and the ``n_holes`` diagnostic.
        error_variance : array_like or str, optional
            Variance of each sample's measurement error, for data of different quality (kriging only).
            It is added to the sample's diagonal entry in the kriging system, so the estimate no longer
            honors a noisy value and leans towards its neighbors. Cokriging, disjunctive kriging and the
            simulators do not take it.
        domains : array_like, optional
            Domain label of each sample: strings, numbers or booleans. A target is then estimated from the
            samples of its own domain, plus those of other domains within `Search` ``soft``. Samples
            sharing a location are dropped within a domain only; where a search reaches several at one
            location, it uses the one of the target's domain, or else the first. `predict` then needs
            domains too.
        domain_column : str, optional
            The column of `coords` holding the domains; instead of `domains`.
        """
        self._unit = unit_of(values, coords)
        self._coords_unit = getattr(coords, "length_unit", None)
        self._coords_crs = _crs(coords)
        length = getattr(self, "_length_unit", None)
        moving = length and self._coords_unit and length != self._coords_unit
        if moving and getattr(self, "_undeclared", None):
            raise InvalidInput(
                f"the samples are in {self._coords_unit} and lengths given in {length}, but "
                f"{' and '.join(self._undeclared)} declare no length unit; give them length_unit"
            )
        self._engine._set_units(self._unit, self._coords_unit, length)
        self._engine.fit(
            _moved(coords, length, self._coords_unit),
            values,
            holes=holes,
            error_variance=error_variance,
            domains=domains,
            domain_column=domain_column,
        )
        return self

    def predict(
        self,
        targets,
        *,
        return_variance: bool = False,
        anisotropy=None,
        diagnostics: bool = False,
        domains=None,
        domain_column=None,
    ):
        """Estimates at targets; NaN where the search found too few samples.

        Parameters
        ----------
        targets : array_like, PointSet or BlockModel
        return_variance : bool
            Also return the kriging variance.
        anisotropy : LocalAnisotropy, optional
            Orients each target's variogram and search.
        diagnostics : bool
            Return a Table instead: ``value``, ``variance``, ``efficiency`` (kriging efficiency),
            ``slope`` (slope of regression), ``n_samples``, ``pass`` (the search, from 1, that filled each
            target), ``n_holes`` (distinct holes among the samples used; untagged samples count one each),
            ``mean_distance`` (to the samples used), ``negative_weight_sum``, ``lagrange`` (the Lagrange
            multiplier; 0 for simple kriging, NaN where undefined), ``max_samples_reached`` (1 where the
            search returned `max_samples`), ``n_other_domain`` (samples used from domains other than the
            target's), ``support_variance`` (the variance of the target's support, the sill for points and
            sill minus the mean variogram within the block for blocks, nugget excluded),
            ``estimate_variance`` (the variance of the estimator; the further below ``support_variance``,
            the smoother the estimates) and ``target_met`` (1 where the samples used reach the search's
            `target_slope` or `target_efficiency`, 0 where even `max_samples` fall short, NaN without
            one). NaN where unestimated.
        domains : array_like or label, optional
            Domain label of each target, or one label for all of them; required when fitted with domains.
            Targets of a domain without samples stay NaN.
        domain_column : str, optional
            The column of `targets` holding their domains; instead of `domains`.

        Returns
        -------
        ndarray, tuple of ndarray or Table
            Estimates in `unit`, variances in its square.
        """
        data_unit, target_unit = getattr(self, "_coords_unit", None), getattr(targets, "length_unit", None)
        if data_unit and target_unit and data_unit != target_unit:
            raise InvalidInput(
                f"samples are in {data_unit} and targets in {target_unit}; convert one with to_length_unit('{data_unit}')"
            )
        _same_crs(("samples", getattr(self, "_coords_crs", None)), ("targets", _crs(targets)))
        out = self._engine.predict(
            _moved(targets, getattr(self, "_length_unit", None), target_unit or data_unit),
            return_variance=return_variance,
            anisotropy=anisotropy,
            diagnostics=diagnostics,
            domains=domains,
            domain_column=domain_column,
        )
        unit = self.unit
        if diagnostics:
            return _labelled(out, {"value": unit, "variance": squared(unit)})
        if return_variance:
            return tag(out[0], unit), tag(out[1], squared(unit))
        return tag(out, unit)

    def cross_validate(self, *, folds: int | None = None) -> CrossValidation:
        """Re-estimates every sample from the others, through the same search passes.
        Block kriging runs at point support as ordinary kriging, and indicator kriging
        compares estimated probabilities against the 0/1 indicators.

        Parameters
        ----------
        folds : int, optional
            Leave-one-out when None; otherwise k-fold, each sample estimated without the samples of its
            fold. Samples fitted with `holes` keep their holes whole: the ``j``-th of the sorted hole ids
            goes to fold ``j % folds``. An untagged sample ``i`` goes to fold ``i % folds``, so without
            holes and with `folds` equal to the number of samples this is leave-one-out. Folds span all
            domains; each held-out sample is estimated in its own domain.
        """
        estimate, variance = self._engine.cross_validate(folds=folds)
        unit = self.unit
        return CrossValidation(
            tag(self._engine.values, unit),
            tag(estimate, unit),
            tag(variance, squared(unit)),
        )

    def with_search(self, search: Searches):
        """A copy of the estimator, fitted samples included, with `search` in place of its searches.

        Parameters
        ----------
        search : Search or sequence of Search
            One search, or passes: targets one leaves unestimated go to the next.
        """
        estimator = type(self).__new__(type(self))
        estimator._engine = self._engine.with_search(search)
        estimator._search = search
        estimator._unit = getattr(self, "_unit", None)
        estimator._coords_unit = getattr(self, "_coords_unit", None)
        estimator._coords_crs = getattr(self, "_coords_crs", None)
        estimator._variogram_unit = getattr(self, "_variogram_unit", None)
        estimator._length_unit = _parameters_unit(search, estimator._variogram_unit)
        if estimator._length_unit != getattr(self, "_length_unit", None):
            raise InvalidInput("with_search needs a search in the length unit of the fitted samples")
        return estimator

    def to_parquet(self, path) -> None:
        """Writes the samples as Parquet columns and the parameters as JSON in the file metadata.

        Parameters
        ----------
        path : str or PathLike
        """
        self._engine.to_parquet(path, type(self).__name__)

    @classmethod
    def from_parquet(cls, path):
        """Reads `to_parquet` output; predictions match the saved estimator's bit for bit.

        Parameters
        ----------
        path : str or PathLike

        Raises
        ------
        InvalidInput
            If the file holds another class or a newer format.
        """
        estimator = cls.__new__(cls)
        estimator._engine = _Estimator.from_parquet(path, cls.__name__)
        estimator._unit, estimator._coords_unit, estimator._length_unit = estimator._engine._units
        return estimator


class OrdinaryKriging(_Base):
    """Kriging with an unknown, locally constant mean (weights sum to 1)."""

    def __init__(self, variogram: Variogram, search: Searches):
        super().__init__("ordinary", search, variogram)


class SimpleKriging(_Base):
    """Kriging with a known global `mean`.

    Raises
    ------
    InvalidInput
        If `variogram` has a structure without a sill (power), which simple kriging cannot use.
    """

    def __init__(self, variogram: Variogram, search: Searches, *, mean: float = 0.0):
        super().__init__("simple", search, variogram, mean=mean)


class IndicatorKriging(_Base):
    """Ordinary kriging of the indicator `value <= threshold`; estimates are probabilities."""

    _estimate_unit = "ratio"

    def __init__(self, variogram: Variogram, search: Searches, threshold: float | str):
        """`threshold` is in the unit of the values, or text such as ``"1 g/t"`` converted to it at `fit`."""
        self._threshold, self._parameters = threshold, (search, variogram)
        super().__init__(
            "indicator", search, variogram, threshold=0.0 if isinstance(threshold, str) else threshold
        )

    def fit(self, coords, values, **kwargs):
        if isinstance(getattr(self, "_threshold", None), str):
            value, unit = _quantity(self._threshold)
            data = unit_of(values, coords)
            if data is None:
                raise InvalidInput(f"threshold is in {unit}, but the values have no unit to convert it to")
            search, variogram = self._parameters
            self._engine = _Estimator(
                "indicator", search, variogram, threshold=value * _conversion(unit, data)
            )
        return super().fit(coords, values, **kwargs)

    def with_search(self, search: Searches):
        estimator = super().with_search(search)
        if hasattr(self, "_threshold"):
            estimator._threshold = self._threshold
        if hasattr(self, "_parameters"):
            _, variogram = self._parameters
            estimator._parameters = (search, variogram)
        return estimator


class UniversalKriging(_Base):
    """Kriging with a polynomial drift of `degree` (0, 1 or 2) in the coordinates."""

    def __init__(self, variogram: Variogram, search: Searches, *, degree: int = 1):
        super().__init__("universal", search, variogram, degree=degree)


class ExternalDriftKriging(_Base):
    """Kriging with a polynomial drift of `degree` (0, 1 or 2; 0 by default) plus one column per external
    drift variable, evaluated at the samples with `fit` and at the targets with `predict`."""

    def __init__(
        self, variogram: Variogram, search: Searches, drift: str | Sequence[str], *, degree: int = 0
    ):
        names = [drift] if isinstance(drift, str) else list(drift)
        super().__init__("external_drift", search, variogram, degree=degree, drift=names)


class FactorialKriging(_Base):
    """Estimates only the selected components: `structures` by distinct index, plus the nugget if asked."""

    def __init__(self, variogram: Variogram, search: Searches, structures, *, nugget: bool = False):
        super().__init__("factorial", search, variogram, structures=list(structures), nugget=nugget)


class BlockKriging(_Base):
    """Ordinary kriging of block averages; targets are block centers of `size`.

    `size` runs along the axes of a rotated BlockModel given as targets, and
    along the world axes for coordinates. Each size must be finite and > 0,
    and `discretization` at least 1 per axis, or InvalidInput is raised; a
    ``(1, 1, 1)`` discretization is point support, nugget included.
    """

    def __init__(self, variogram: Variogram, search: Searches, size, *, discretization=(4, 4, 1)):
        super().__init__("block", search, variogram, size=list(size), discretization=tuple(discretization))


class BayesianKriging(_Base):
    """Kriging with a Gaussian prior on the drift coefficients.

    `prior_mean` and `prior_variance` are per coefficient of the polynomial
    in world coordinates, in the order ``1, x, y, z, x**2, x*y, x*z, y**2,
    y*z, z**2``; their length selects the axes, so 3 at degree 1 is
    ``1, x, y``. The variances are independent in world coordinates, finite
    and at least 0; 0 fixes a coefficient at its mean. `degree` is 0, 1 or 2.
    """

    def __init__(
        self, variogram: Variogram, search: Searches, prior_mean, prior_variance, *, degree: int = 0
    ):
        super().__init__(
            "bayesian",
            search,
            variogram,
            degree=degree,
            prior_mean=list(prior_mean),
            prior_variance=list(prior_variance),
        )


class InverseDistance(_Base):
    """Inverse-distance weighting with a finite `power` >= 0; a `variogram` supplies anisotropic distances."""

    def __init__(self, search: Searches, *, power: float = 2.0, variogram: Variogram | None = None):
        super().__init__("inverse_distance", search, variogram, power=power)


class NearestNeighbor(_Base):
    def __init__(self, search: Searches, *, variogram: Variogram | None = None):
        super().__init__("nearest", search, variogram)


class MovingAverage(_Base):
    def __init__(self, search: Searches, *, variogram: Variogram | None = None):
        super().__init__("moving_average", search, variogram)


class MovingMedian(_Base):
    def __init__(self, search: Searches, *, variogram: Variogram | None = None):
        super().__init__("moving_median", search, variogram)


class LocalLeastSquares(_Base):
    """Local polynomial of `degree` (0, 1 or 2) fitted to the neighbors."""

    def __init__(self, search: Searches, *, degree: int = 1, variogram: Variogram | None = None):
        super().__init__("local_least_squares", search, variogram, degree=degree)


def weight_declustering(coords, values, targets, *, estimator: _Base) -> Declustering:
    """Declustering weights from estimation weights: each sample's weight is the sum of the weights it receives
    when `estimator` estimates `targets`, scaled to sum to the number of samples, as in `cell_declustering`.

    A sample alone in a sparse area informs many targets and gets a large weight; samples in a cluster share
    the targets around them. Targets the search leaves unestimated add nothing, so they should cover the domain
    and no more. Kriging can give negative weights, so a screened sample's weight can be below 0.

    Parameters
    ----------
    coords : array_like, PointSet or BlockModel
        Sample locations, ``(n, 2)`` or ``(n, 3)``, or a container whose column `values` may name.
    values : array_like or str
    targets : array_like, PointSet or BlockModel
        A dense set of points, or blocks (their centroids), covering the domain.
    estimator : OrdinaryKriging, SimpleKriging, UniversalKriging, BlockKriging, IndicatorKriging,
        InverseDistance, NearestNeighbor or MovingAverage
        Its search passes and variogram, and its weights; it is not fitted or changed. `NearestNeighbor` gives
        polygon declustering at the resolution of the targets.

    Returns
    -------
    Declustering
        ``weights`` per sample, samples sharing a location sharing one weight, and the declustered ``mean``;
        ``cell_size`` is NaN.
    """
    data_unit, target_unit = getattr(coords, "length_unit", None), getattr(targets, "length_unit", None)
    if data_unit and target_unit and data_unit != target_unit:
        raise InvalidInput(
            f"samples are in {data_unit} and targets in {target_unit}; convert one with to_length_unit('{data_unit}')"
        )
    _same_crs(("samples", _crs(coords)), ("targets", _crs(targets)))
    coords_unit = data_unit or target_unit
    length = getattr(estimator, "_length_unit", None)
    if length and coords_unit and length != coords_unit and getattr(estimator, "_undeclared", None):
        raise InvalidInput(
            f"the samples are in {coords_unit} and lengths given in {length}, but "
            f"{' and '.join(estimator._undeclared)} declare no length unit; give them length_unit"
        )
    return estimator._engine._declustering(
        _moved(coords, length, coords_unit),
        values,
        _moved(targets, length, coords_unit),
    )


def global_bias(estimate, data, *, weights=None, data_weights=None) -> dict[str, float]:
    """Means of an estimate and of the data it came from, weighted by e.g. block volumes and
    declustering weights, and the relative difference ``estimate / data - 1``.
    """
    estimate, data = np.asarray(estimate, dtype=float), np.asarray(data, dtype=float)
    ok, okd = np.isfinite(estimate), np.isfinite(data)
    m = np.average(estimate[ok], weights=None if weights is None else np.asarray(weights)[ok])
    d = np.average(data[okd], weights=None if data_weights is None else np.asarray(data_weights)[okd])
    return {"estimate_mean": float(m), "data_mean": float(d), "relative": float(m / d - 1)}


def calibrate_search(
    estimator,
    searches,
    targets,
    *,
    folds=None,
    weights=None,
    cutoffs=None,
    anamorphosis=None,
    cross_validation: bool = True,
    domains=None,
    domain_column=None,
    data=None,
    suggest=None,
    target_slope: float = 0.9,
) -> Table | tuple[Search | list[Search] | None, Table]:
    """Scores candidate searches for a fitted estimator, one row per scenario, to compare side by side.

    Each scenario re-estimates `targets` through `estimator.with_search`, so method, variogram and samples stay
    fixed. Scenarios run one after the other, each in parallel over the targets. No scenario is picked unless
    `suggest` asks for one: the scores trade smoothing against conditional bias, and the choice is the user's.

    Parameters
    ----------
    estimator : kriging estimator
        Fitted, e.g. `BlockKriging` for blocks.
    searches : sequence
        The scenarios: each a `Search`, or a sequence of them as passes.
    targets : array_like, PointSet or BlockModel
        Where to estimate, usually the blocks.
    folds : int, optional
        Cross-validation folds; leave-one-out when None.
    weights : array_like or str, optional
        Declustering weights of the fitted samples, for the cross-validation scores and the global bias, or the
        column of `data` holding them.
    cutoffs : sequence of float, optional
        Cutoffs for tonnage and metal ratios against the discrete Gaussian block-support reference.
    anamorphosis : HermiteAnamorphosis, optional
        Fitted on the samples (declustered if they are clustered); required with `cutoffs`. Its change-of-support
        coefficient is solved so that the block variance relative to the point variance matches the variogram's,
        ``block_variance / sill``.
    cross_validation : bool
        Adds the cross-validation scores. It runs at point support with the same variogram and passes, so block
        kriging is cross-validated as ordinary kriging.
    domains : array_like or label, optional
        Domain label of each target, or one label for all of them, as in `predict`; required when the estimator
        was fitted with domains. Cross-validation and the global bias then cover the samples of those domains only.
    domain_column : str, optional
        The column of `targets` holding their domains; instead of `domains`.
    data : PointSet or Table, optional
        The fitted samples, when `weights` is a column name.
    suggest : dict, optional
        A grid to vary the one scenario of `searches` over: ``max_samples`` (sequence of int), ``factors``
        (sequence of float, multipliers of its radius, as in `Search.passes`) and ``min_holes`` (sequence of int
        or None); a key left out keeps the scenario's own value. Every cell sets each pass of the scenario.
    target_slope : float
        With `suggest`, the ``slope_mean`` the suggested search must reach.

    Returns
    -------
    Table
        ``scenario`` (index in `searches`); ``estimate_variance`` (variance of the estimates),
        ``block_variance`` (sill minus the mean variogram within a target, nugget excluded; the sill for point
        estimators), ``variance_ratio`` (their ratio), ``model_variance_ratio`` (mean Var(Z*) of the targets over
        the block variance, the ratio the model predicts); ``slope_mean``, ``slope_p10``, ``efficiency_mean``,
        ``efficiency_p10`` (slope of regression and kriging efficiency, mean and 10th percentile);
        ``negative_weight_sum`` (mean); ``estimated`` and ``first_pass`` (fractions of the targets estimated and
        filled by the first pass); ``cv_rmse``, ``cv_mean_error`` (estimate minus actual) and ``cv_slope`` (of
        actual on estimate), declustered with `weights`; ``global_bias`` (mean estimate over the declustered data
        mean, minus 1); with `cutoffs`, ``tonnage_ratio_<cutoff>`` and ``metal_ratio_<cutoff>`` (estimated over
        reference proportion above the cutoff, and metal above it).

        With `suggest`, a tuple of the suggested scenario and the table: the cheapest cell (fewest ``max_samples``,
        then smallest ``factor``, then fewest ``min_holes``) that estimates as many targets as the cell that
        estimates the most and whose ``slope_mean`` reaches `target_slope`; None when none does. Cells are scored on
        the targets they estimate, so a cell that leaves targets out does not qualify. The table holds every cell in
        that order, with ``max_samples``, ``factor`` and ``min_holes`` (NaN for None) columns; a cell that estimates
        no target gets ``estimated`` 0 and NaN scores.

    Raises
    ------
    InvalidInput
        If `cutoffs` come without an anamorphosis or a variogram, `weights` do not match the fitted samples, or a
        scenario estimates no target.
    """
    if isinstance(searches, Search) or not len(searches):
        raise InvalidInput("searches must be a non-empty sequence of scenarios, each a Search or passes")
    grid = None
    if suggest is not None:
        if len(searches) != 1:
            raise InvalidInput("suggest varies one scenario; give searches=[base]")
        grid = _grid(searches[0], suggest)
        searches = [scenario for *_, scenario in grid]
    if cutoffs is not None and anamorphosis is None:
        raise InvalidInput("cutoffs need a fitted HermiteAnamorphosis")
    if domain_column is not None:
        if domains is not None:
            raise InvalidInput("give one of domains or domain_column")
        domains = column(targets, domain_column, "domain_column")
    engine = estimator._engine
    values = engine.values
    if isinstance(weights, str) and data is None:
        raise InvalidInput(f'weights names column "{weights}"; pass the fitted samples as data=')
    if weights is not None:
        weights = np.asarray(column(data, weights, "weights"), dtype=float)
        if weights.shape != values.shape:
            raise InvalidInput(
                f"{len(weights)} weights for {len(values)} fitted samples (samples sharing a location keep one)"
            )
    keep = np.ones(len(values), dtype=bool)
    if domains is not None and engine._sample_domains is not None:
        scalar = isinstance(domains, str) or np.ndim(domains) == 0
        wanted = {domains} if scalar else set(np.asarray(domains).tolist())
        keep = np.array([label in wanted for label in engine._sample_domains], dtype=bool)
    kept_weights = None if weights is None else weights[keep]
    cutoffs = [] if cutoffs is None else [float(c) for c in cutoffs]
    rows = []
    for i, scenario in enumerate(searches):
        candidate = estimator.with_search(scenario)
        d = candidate.predict(targets, diagnostics=True, domains=domains)
        row = {"scenario": i}
        if grid is not None:
            m, f, h, _ = grid[i]
            row |= {"max_samples": m, "factor": f, "min_holes": np.nan if h is None else h}
        if grid is not None and not np.isfinite(d["value"]).any():
            row["estimated"] = 0.0
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                row |= _scores(d, values[keep], kept_weights)
            if cutoffs:
                estimate = d["value"][np.isfinite(d["value"])]
                row |= _recoveries(estimate, row["block_variance"], engine.variogram, anamorphosis, cutoffs)
        if cross_validation:
            estimate = np.asarray(candidate.cross_validate(folds=folds).estimate, dtype=float)
            row |= _cross_validation(values[keep], estimate[keep], kept_weights)
        rows.append(row)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    table = Table({key: np.asarray([row.get(key, np.nan) for row in rows], dtype=float) for key in keys})
    if grid is None:
        return table
    widest = max(row["estimated"] for row in rows)
    reached = (
        s
        for row, s in zip(rows, searches, strict=True)
        if row["estimated"] == widest and row.get("slope_mean", np.nan) >= target_slope
    )
    return next(reached, None), table


def _grid(base, suggest):
    """``(max_samples, factor, min_holes, scenario)`` for each cell of `suggest` around `base`, cheapest first."""
    unknown = set(suggest) - {"max_samples", "factors", "min_holes"}
    if unknown:
        raise InvalidInput(
            f"suggest takes max_samples, factors and min_holes, not {', '.join(sorted(unknown))}"
        )
    passes = [base] if isinstance(base, Search) else list(base)
    sizes = sorted(suggest.get("max_samples", [passes[0].max_samples]))
    factors = sorted(suggest.get("factors", [1.0]))
    holes = sorted(suggest.get("min_holes", [passes[0].min_holes]), key=lambda h: -1 if h is None else h)
    cells = []
    for m, f, h in itertools.product(sizes, factors, holes):
        varied = [p._vary(f, m, h) for p in passes]
        cells.append((m, f, h, varied[0] if isinstance(base, Search) else varied))
    return cells


def _scores(d, values, weights) -> dict[str, float]:
    ok = np.isfinite(d["value"])
    if not ok.any():
        raise InvalidInput("a scenario estimated no target; widen its search")
    estimate = d["value"][ok]
    block, spread = np.mean(d["support_variance"][ok]), np.var(estimate)
    return {
        "estimate_variance": float(spread),
        "block_variance": float(block),
        "variance_ratio": float(spread / block),
        "model_variance_ratio": float(np.mean(d["estimate_variance"][ok]) / block),
        "slope_mean": float(np.mean(d["slope"][ok])),
        "slope_p10": float(np.percentile(d["slope"][ok], 10)),
        "efficiency_mean": float(np.mean(d["efficiency"][ok])),
        "efficiency_p10": float(np.percentile(d["efficiency"][ok], 10)),
        "negative_weight_sum": float(np.mean(d["negative_weight_sum"][ok])),
        "estimated": float(ok.mean()),
        "first_pass": float(np.mean(d["pass"] == 1)),
        "global_bias": global_bias(estimate, values, data_weights=weights)["relative"],
    }


def _recoveries(estimate, block_variance, variogram, anamorphosis, cutoffs) -> dict[str, float]:
    if variogram is None or not np.isfinite(block_variance):
        raise InvalidInput("cutoffs need a kriging estimator with a variogram")
    target = min(block_variance / variogram.sill, 1.0) * anamorphosis.variance_
    low, high = 0.0, 1.0
    for _ in range(60):
        r = (low + high) / 2
        low, high = (r, high) if anamorphosis.block(r).variance_ < target else (low, r)
    reference = anamorphosis.block(high).grade_tonnage(cutoffs)
    row = {}
    for c, tonnage, metal in zip(cutoffs, reference["tonnage"], reference["metal"], strict=True):
        above = estimate >= c
        row[f"tonnage_ratio_{c:g}"] = float(np.mean(above)) / tonnage
        row[f"metal_ratio_{c:g}"] = float(np.mean(np.where(above, estimate, 0.0))) / metal
    return row


def _cross_validation(actual, estimate, weights) -> dict[str, float]:
    ok = np.isfinite(estimate)
    if not ok.any():
        return dict.fromkeys(("cv_rmse", "cv_mean_error", "cv_slope"), np.nan)
    a, e = actual[ok], estimate[ok]
    w = None if weights is None else weights[ok]
    da, de = a - np.average(a, weights=w), e - np.average(e, weights=w)
    return {
        "cv_rmse": float(np.sqrt(np.average((e - a) ** 2, weights=w))),
        "cv_mean_error": float(np.average(e - a, weights=w)),
        "cv_slope": float(np.average(da * de, weights=w) / np.average(de**2, weights=w)),
    }


_OPS = {"<": np.less, "<=": np.less_equal, ">": np.greater, ">=": np.greater_equal}


def classify(criteria, rules, *, default="unclassified", domains=None, domain_column=None) -> np.ndarray:
    """Labels each block with the first rule whose conditions all hold.

    Parameters
    ----------
    criteria : Table or dict of str to array_like
        Per-block metrics, e.g. ``slope``, ``efficiency`` from ``predict(..., diagnostics=True)``,
        ``nearest_dist``, ``n_holes`` from `neighborhood_stats` and distances from `hole_distance`.
    rules : sequence of (str, dict), or dict of domain to such a sequence
        ``(label, {metric: (op, threshold)})`` in priority order; `op` is one of
        ``<``, ``<=``, ``>``, ``>=``. NaN never satisfies a condition. With `domains`, a dict
        gives each domain its own rules; the ``None`` key covers domains not listed, and blocks
        of other domains get `default`.
    default : str
        Label where no rule holds.
    domains : array_like, optional
        Domain of each block, the keys of `rules`.
    domain_column : str, optional
        The column of `criteria` holding the domains; instead of `domains`.

    Examples
    --------
    >>> classify(d, [("measured", {"slope": (">=", 0.8), "n_holes": (">=", 3)}),
    ...              ("indicated", {"slope": (">=", 0.5)})], default="inferred")
    """
    n = criteria.num_rows if hasattr(criteria, "num_rows") else len(next(iter(criteria.values())))
    if domain_column is not None:
        if domains is not None:
            raise InvalidInput("give one of domains or domain_column")
        domains = column(criteria, domain_column, "domain_column")
    if domains is None:
        if isinstance(rules, dict):
            raise InvalidInput("rules by domain need domains")
        groups = [(np.ones(n, dtype=bool), rules)]
    else:
        domains = np.asarray(domains)
        if len(domains) != n:
            raise InvalidInput("one domain per block")
        if not isinstance(rules, dict):
            rules = {None: rules}
        rest = np.ones(n, dtype=bool)
        groups = []
        for key, group in rules.items():
            if key is not None:
                inside = domains == key
                groups.append((inside, group))
                rest &= ~inside
        if None in rules:
            groups.append((rest, rules[None]))
    out = np.full(n, default, dtype=object)
    for free, group in groups:
        free = free.copy()
        for label, conditions in group:
            hit = free.copy()
            for name, (op, threshold) in conditions.items():
                if op not in _OPS:
                    raise InvalidInput(f"unknown operator {op!r}; use one of {', '.join(_OPS)}")
                hit &= _OPS[op](np.asarray(column(criteria, name, "criteria"), dtype=float), threshold)

            out[hit] = label
            free &= ~hit
    return out.astype(str)
