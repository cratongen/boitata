# Validation, classification and protocol

A resource model is a quantitative hypothesis that must pass independent checks before reporting tonnes and metal. This guide covers model validation, resource classification, and zero-import data exchange across the Cratongen library family.

## Five core validation checks

Run these checks on every estimated or simulated model:

1. **Global bias (`bt.global_bias`)**: compare the volume-weighted block mean against both the declustered composite mean and a nearest-neighbor block model inside each domain.
2. **Cross-validation (`estimator.cross_validate()`)**: re-estimate each sample from its neighbors using the exact production variogram and search. Check mean error near zero, low RMSE, and regression slope near 1.0.
3. **Conditional bias (`predict(..., diagnostics=True)`)**: inspect per-block slope of regression and kriging efficiency. A slope well below 1.0 indicates that high estimated blocks systematically overestimate true block grades.
4. **Local swaths (`bt.swath`, `bt.plot.swath`)**: compare mean grades slice by slice along easting, northing, and elevation against declustered composites and nearest-neighbor blocks.
5. **Realization reproduction (`bt.check_realizations`)**: for simulations, confirm that realizations honor conditioning data exactly and reproduce both the declustered histogram and the target normal-score variogram within expected ergodic fluctuations.

<figure class="bt-figure">
--8<-- "svg/l06-conditional-bias.svg"
<figcaption><b>Figure 1.</b> When the slope of true grade on estimated grade is 1.0, estimates are conditionally unbiased. A slope below 1.0 overstates high-grade blocks.</figcaption>
</figure>

<figure class="bt-figure">
--8<-- "svg/l06-grade-tonnage.svg"
<figcaption><b>Figure 2.</b> Grade-tonnage curves compare recoverable tonnage and mean grade above cutoff across candidate estimators or support scales.</figcaption>
</figure>

## Reporting and resource classification

Compute tonnes, mean grade, and contained metal across cutoffs and domains with `bt.grade_tonnage`:

```python
report = bt.grade_tonnage(
    "zn",
    cutoffs=[0.0, 3.0, 5.0],
    weights=blocks.volumes,
    density="density",
    categories="LENS",
    data=blocks,
)
```

Classify blocks into Measured, Indicated, and Inferred categories with `bt.classify`, combining search pass, kriging slope, kriging efficiency, and equivalent drill spacing (`bt.data_spacing`). Rules evaluate in order and the first matching rule wins. Apply `bt.smooth_classes(blocks, classes, window=(3, 3, 1))` afterward to remove isolated single-block artifacts ("spotted dog" patterns) while respecting domain boundaries.

To evaluate infill drilling plans quantitatively, run `bt.spacing_study` and `bt.uncertainty_curve` to relate drill spacing to production-period grade uncertainty and find the `bt.required_spacing` for a target confidence threshold.

## The `minetypes` exchange protocol

`boitatá` belongs to the Cratongen family of standalone mining and geoscience libraries (`wireframes`, `transiograms`, `segyrs`, `geophysics`, `mineplanning`, `minescheduling`, `orebodies`). No library imports another. Instead, every container implements `__minetypes__()`, returning a plain Python dictionary of NumPy arrays, units, categories, CRS, and layout metadata.

```python
spec = samples.__minetypes__()
spec["kind"], spec["coords"].shape  # ("point_set", (n, 3))

back = bt.PointSet.from_minetypes(foreign_points)
shell = bt.block_shell(foreign_block_model)
```

Every `boitatá` function accepts any object implementing `__minetypes__()` wherever it accepts a native container. Protocol rules guarantee safe handoffs:

- **Zero-copy where possible**: coordinates and null-free numeric columns export as read-only NumPy views. Nullable columns, string codes (`int32`, `-1` for null), sub-block extents, and drill hole arrays export as safe copies.
- **Survey dip convention**: `__minetypes__()` exports survey dip negative downward (`-90` for a vertical hole) and converts automatically on import.
- **CRS and unknown units**: CRS strings and unknown external unit labels (such as `wt%`, `pH`, or `kcal/kg`) round-trip verbatim through containers. Calling `convert_units` on an unrecognized unit raises `InvalidInput` naming the column and unit.
- **Mesh I/O handoff**: read and write OBJ, STL, PLY, OFF, DXF, and VTK meshes with `wireframes` (`wf.read_mesh`, `wf.write`), and pass the returned mesh directly to `boitatá` functions or wrap it with `bt.Mesh.from_minetypes`.

See the [validation and classification example](../examples/workflows/14-validation-and-classification/example_14.md) and the four end-to-end [case studies](../examples/case-studies/index.md).
