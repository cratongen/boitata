# Drill holes, compositing and domains

Resource estimation begins with raw collar, survey, assay, and lithology tables. Before modeling grades, you must validate trajectories, bring irregular assay intervals onto a uniform sample support, and split the deposit into stationary geological domains.

## Sample support and the volume-variance effect

Every sample has a value, a location, and a volume (its support). A 1 m core assay averages a few kilograms of rock, while a 10 m mining block averages thousands of tonnes. Larger supports keep the same global mean as smaller supports, yet they have a smaller variance and narrower extremes.

<figure class="bt-figure">
--8<-- "svg/l01-volume-variance.svg"
<figcaption><b>Figure 1.</b> Increasing support volume preserves the global mean while pulling the distribution inward toward the mean.</figcaption>
</figure>

Mixing 0.5 m high-grade vein assays with 3 m background assays inside one estimator violates constant support. Compositing equalizes the downhole length before exploratory statistics, variography, and kriging.

## Validating and desurveying drill holes

A `Drillholes` object combines collars (`HOLE_ID`, `X`, `Y`, `Z`), downhole surveys (`HOLE_ID`, `DEPTH`, `AZIMUTH`, `DIP`), and interval tables (`HOLE_ID`, `FROM`, `TO`, plus assay or rock columns).

<figure class="bt-figure">
--8<-- "svg/l01-drillhole.svg"
<figcaption><b>Figure 2.</b> Desurveying integrates collar coordinates with downhole azimuth and dip stations to place every interval midpoint in 3D space.</figcaption>
</figure>

Always audit raw tables before desurveying. `check_drillholes` flags overlapping intervals, negative lengths, intervals past total hole depth, missing collars, and sharp doglegs. `fix_drillholes` resolves standard overlap and gap issues, and `topography` checks collars against a triangulated ground surface to flag elevation typos.

When assays and lithology live in separate interval tables, combine them with `bt.merge_intervals(assays, lithology)`. This splits intervals at every boundary so each piece carries both its grades and its logged geology without averaging across contacts.

## Compositing without losing metal

Call `drillholes.composite(length, columns, domain=...)` to create equal-length composites. Setting `domain="LITH"` restarts compositing at every domain contact so composites never mix ore and waste.

<figure class="bt-figure">
--8<-- "svg/l01-compositing.svg"
<figcaption><b>Figure 3.</b> Domain-constrained compositing cuts intervals at fixed downhole lengths and stops at geological contacts.</figcaption>
</figure>

Control short trailing intervals at the end of each domain run with `residual=`:

- `residual="keep"` retains short tails as separate composites.
- `residual="merge"` distributes short tails into neighboring composites within the same run.
- `residual="drop"` discards tails shorter than `min_fraction * length`.

Each composited grade column returns a paired `<grade>_length` column recording the assayed length inside that composite. Unsampled gaps are excluded from the average rather than treated as zero. Summing `grade * <grade>_length` across composites reproduces the raw assay metal sum whenever tails are not dropped.

## Domain assignment and solid proportions

You assign geological domains to samples and blocks in three ways:

1. **From logged intervals**: merge lithology into assays and composite with `domain="LITH"`.
2. **From closed wireframes**: test `mesh.contains(points)` for samples, compute exact cell fractions with `mesh.proportion(blocks)`, or split parent blocks along contacts with `blocks.subblock([(mesh, "inside", label), ...], n)`.
3. **From surfaces or polygons**: label blocks below a topography or horizon surface with `BlockModel.from_meshes(..., rules=[(surface, "below", "SAP")])`, or test plan boundaries with `bt.point_in_polygon`.

Total labeled volume alone does not verify a sub-blocked model because over-labeled and under-labeled slivers can cancel. Check both the total volume against `mesh.volume` and the misplaced volume using `mesh.proportion`.

See the [drill holes and compositing example](../examples/workflows/02-drillholes-and-compositing/example_02.md) and the [block models and solids example](../examples/workflows/03-block-models-and-solids/example_03.md) for runnable checks.
