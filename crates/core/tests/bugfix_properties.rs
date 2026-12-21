use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use arrow_array::{Float64Array, RecordBatch, RecordBatchOptions, StringArray};
use arrow_schema::{DataType, Field, Schema};
use boitata_core::{
    BlockModel, Categories, Error, Geometry, Mesh, Polylines, block_frame, crs, rng,
    rotation_matrix, units,
};
use nalgebra::Vector3;
use proptest::prelude::*;

fn box_mesh(lo: [f64; 3], hi: [f64; 3]) -> Mesh {
    let [x0, y0, z0] = lo;
    let [x1, y1, z1] = hi;
    let vertices = vec![
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y1, z0],
        [x0, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
    ];
    let triangles = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [2, 3, 7],
        [2, 7, 6],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ];
    Mesh::new(vertices, triangles).unwrap()
}

fn grade_batch() -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![Field::new("au", DataType::Float64, true)]));
    RecordBatch::try_new(schema, vec![Arc::new(Float64Array::from(vec![1.0, 2.5]))]).unwrap()
}

fn empty_batch() -> RecordBatch {
    RecordBatch::new_empty(Arc::new(Schema::empty()))
}

fn empty_rows(n: usize) -> RecordBatch {
    RecordBatch::try_new_with_options(
        Arc::new(Schema::empty()),
        vec![],
        &RecordBatchOptions::new().with_row_count(Some(n)),
    )
    .unwrap()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    // Commit 855278b4: unregistered unit labels survive carry_units verbatim and
    // refuse only unit conversion, naming both column and label.
    #[test]
    fn prop_carry_units_preserves_opaque_labels(
        label in "[A-Za-z][A-Za-z0-9_/%-]{0,12}"
            .prop_filter("unregistered label", |s| units::conversion(s, "ppm").is_err()
                && units::conversion(s, "m").is_err()
                && units::conversion(s, "g/cm3").is_err()
                && units::conversion(s, "t").is_err()
                && units::conversion(s, "m3").is_err()
                && units::conversion(s, "m2").is_err()
                && units::conversion(s, "deg").is_err()
                && !s.contains(' ')
                && units::with_unit(&grade_batch(), "au", Some(s)).is_err())
    ) {
        let batch = grade_batch();
        let carried = units::carry_units(&batch, &[("au".into(), label.clone())]).unwrap();
        prop_assert_eq!(units::units(&carried), vec![("au".into(), label.clone())]);
        let err = units::convert_units(&carried, "au", "g/t").unwrap_err().to_string();
        prop_assert!(err.contains("au") && err.contains(&label), "{err}");
    }

    // Commit 32f08797: Polylines::distance measures open parts as lines (no closing
    // segment, never negative with signed=true) and global distance equals min over features.
    #[test]
    fn prop_polylines_open_part_distance_is_line_distance(
        x0 in -50.0..50.0f64,
        y0 in -50.0..50.0f64,
        len1 in 2.0..40.0f64,
        len2 in 2.0..40.0f64,
        px in -60.0..60.0f64,
        py in -60.0..60.0f64,
    ) {
        let a = [x0, y0, 0.0];
        let b = [x0 + len1, y0, 0.0];
        let c = [x0 + len1, y0 + len2, 0.0];
        let attr = RecordBatch::try_from_iter([(
            "name",
            Arc::new(StringArray::from(vec!["dike"])) as arrow_array::ArrayRef,
        )]).unwrap();
        let open = Polylines::new(vec![a, b, c], vec![0, 3], vec![0, 1], vec![false], attr).unwrap();

        let seg_dist = |u: [f64; 3], v: [f64; 3]| -> f64 {
            let (dx, dy) = (v[0] - u[0], v[1] - u[1]);
            let l2 = dx * dx + dy * dy;
            let t = (((px - u[0]) * dx + (py - u[1]) * dy) / l2).clamp(0.0, 1.0);
            ((px - (u[0] + t * dx)).powi(2) + (py - (u[1] + t * dy)).powi(2)).sqrt()
        };
        let expected = seg_dist(a, b).min(seg_dist(b, c));
        let d_unsigned = open.distance([px, py], None, false).unwrap();
        let d_signed = open.distance([px, py], None, true).unwrap();
        let d_feat = open.distance([px, py], Some(0), true).unwrap();
        prop_assert!((d_unsigned - expected).abs() < 1e-10);
        prop_assert!((d_signed - expected).abs() < 1e-10);
        prop_assert!((d_feat - expected).abs() < 1e-10);
        prop_assert!(d_signed >= 0.0);
    }

    // Commit d7ffd451: Geometry::validate rejects any cell counts whose product overflows
    // u64/usize, while accepting valid positive counts.
    #[test]
    fn prop_geometry_rejects_overflowing_cell_counts(
        a in (1usize << 32)..(1usize << 40),
        b in (1usize << 32)..(1usize << 40),
        c in 1usize..16,
    ) {
        let g = Geometry {
            origin: [0.0; 3],
            size: [10.0; 3],
            count: [a, b, c],
            rotation: [0.0; 3],
        };
        prop_assert!(matches!(g.validate(), Err(Error::Geometry(_))));
        prop_assert!(BlockModel::regular(g, empty_batch()).is_err());
    }

    // Commit 027efef3: Mesh::volume rejects any closed mesh with flipped triangle(s),
    // and repair() restores consistent outward winding and exact box volume.
    #[test]
    fn prop_mesh_volume_rejects_inconsistent_winding_and_repair_restores(
        ox in -100.0..100.0f64,
        oy in -100.0..100.0f64,
        oz in -100.0..100.0f64,
        sx in 0.5..50.0f64,
        sy in 0.5..50.0f64,
        sz in 0.5..50.0f64,
        flip_mask in 1u16..4095u16,
    ) {
        let b = box_mesh([ox, oy, oz], [ox + sx, oy + sy, oz + sz]);
        let mut tris = b.triangles().to_vec();
        for (i, t) in tris.iter_mut().enumerate() {
            if (flip_mask >> i) & 1 == 1 {
                t.swap(1, 2);
            }
        }
        let m = Mesh::new(b.vertices().to_vec(), tris).unwrap();
        prop_assert!(m.is_closed());
        // If not all 12 triangles were flipped, winding is inconsistent -> volume() must fail.
        if flip_mask != 0x0FFF {
            prop_assert!(m.volume().is_err());
        }
        let repaired = m.repair(0.0).unwrap();
        let vol = repaired.volume().unwrap();
        let expected = sx * sy * sz;
        prop_assert!((vol - expected).abs() <= 1e-8 * expected, "vol={vol}, expected={expected}");
    }

    // Commit a7812786: CRS parsing and equality checks never panic on arbitrary Unicode
    // strings, including multi-byte UTF-8 sequences crossing byte index 5.
    #[test]
    fn prop_crs_never_panics_on_non_ascii_names(
        prefix in "[a-zA-Zéàüç日本語🌍]{0,6}",
        suffix in "[0-9a-zA-Zéàüç日本語🌍: ]{0,10}",
    ) {
        let name = format!("{prefix}{suffix}");
        let _ = crs::crs_key(&name);
        let _ = crs::Transform::new(&name, "EPSG:4326");
        let _ = crs::Transform::new("EPSG:4326", &name);
        let _ = crs::same_crs(("a", Some(&name)), ("b", Some(&name)));
    }

    // Commit e155f413: Geometry::from_extents rebuilds the exact counts and origin of any
    // randomly rotated grid from its centroids without adding spurious layers.
    #[test]
    fn prop_from_extents_rebuilds_rotated_grid_without_extra_layers(
        origin in prop::array::uniform3(-5000.0..5000.0f64),
        size in prop::array::uniform3(1.0..50.0f64),
        nx in 1usize..5,
        ny in 1usize..5,
        nz in 1usize..4,
        az in 0.0..360.0f64,
        dip in -45.0..45.0f64,
        rake in -45.0..45.0f64,
    ) {
        let rotation = [az, dip, rake];
        let to_world = block_frame(rotation).transpose();
        let orig = Vector3::from(origin);
        let mut centroids = Vec::with_capacity(nx * ny * nz);
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let local = Vector3::new(
                        (i as f64 + 0.5) * size[0],
                        (j as f64 + 0.5) * size[1],
                        (k as f64 + 0.5) * size[2],
                    );
                    centroids.push((orig + to_world * local).into());
                }
            }
        }
        let g = Geometry::from_extents(
            &centroids,
            [size[0], size[1]],
            Some(size[2]),
            [0.5 * size[0], 0.5 * size[1], 0.5 * size[2]],
            rotation,
            [0.0; 3],
        )
        .unwrap();
        prop_assert_eq!(g.count, [nx, ny, nz]);
        prop_assert!((Vector3::from(g.origin) - orig).norm() < 1e-6);
    }

    // Commit 47265a9f: realization_seed(seed, k) mixes seed and index so nearby seeds
    // never alias (unlike seed + k where (s, k+1) == (s+1, k)).
    #[test]
    fn prop_realization_seed_avoids_nearby_seed_aliasing(
        base_seed in 0u64..1_000_000u64,
        base_k in 0u64..1000u64,
    ) {
        let mut seen = HashSet::with_capacity(64);
        for ds in 0..8u64 {
            for dk in 0..8u64 {
                let s = rng::realization_seed(base_seed.wrapping_add(ds), base_k.wrapping_add(dk));
                prop_assert!(seen.insert(s), "collision for base_seed={base_seed}, ds={ds}, dk={dk}");
            }
        }
    }

    // Commit 7349e888: Categories::encode reports exact row counts for unknown labels
    // and round-trips arbitrary known sequences identically.
    #[test]
    fn prop_categories_encode_reports_exact_unknown_counts(
        n_a in 1usize..10,
        n_b in 1usize..10,
        n_unk1 in 1usize..8,
        n_unk2 in 1usize..8,
    ) {
        let c = Categories::new(vec!["ore".into(), "waste".into()], None, BTreeMap::new(), None).unwrap();
        let mut known_seq = vec![Some("ore"); n_a];
        known_seq.extend(vec![Some("waste"); n_b]);
        let codes = c.encode(&known_seq).unwrap();
        let decoded = c.decode(&codes).unwrap();
        prop_assert_eq!(decoded, known_seq.clone());

        let mut with_unknown = known_seq;
        with_unknown.extend(vec![Some("x_bad"); n_unk1]);
        with_unknown.extend(vec![Some("y_bad"); n_unk2]);
        let err = c.encode(&with_unknown).unwrap_err().to_string();
        let tag1 = format!("x_bad ({n_unk1} row{})", if n_unk1 == 1 { "" } else { "s" });
        let tag2 = format!("y_bad ({n_unk2} row{})", if n_unk2 == 1 { "" } else { "s" });
        prop_assert!(err.contains(&tag1) && err.contains(&tag2), "{err}");
        prop_assert!(err.contains("ore") && err.contains("waste"), "{err}");
    }

    // Commit a26604de: Mesh::repair winds an enclosed cavity inward so the net volume
    // equals outer_volume - inner_volume regardless of initial triangle orientations.
    #[test]
    fn prop_mesh_repair_keeps_cavities_wound_inward(
        outer_s in 10.0..40.0f64,
        inner_frac in 0.2..0.7f64,
        flip_outer in any::<bool>(),
        flip_inner in any::<bool>(),
    ) {
        let outer = box_mesh([0.0; 3], [outer_s; 3]);
        let margin = 0.5 * outer_s * (1.0 - inner_frac);
        let inner = box_mesh([margin; 3], [outer_s - margin; 3]);
        let mut verts = outer.vertices().to_vec();
        let offset = verts.len() as u32;
        verts.extend_from_slice(inner.vertices());

        let mut tris: Vec<[u32; 3]> = outer
            .triangles()
            .iter()
            .map(|&t| if flip_outer { [t[0], t[2], t[1]] } else { t })
            .collect();
        tris.extend(inner.triangles().iter().map(|&t| {
            let shifted = [t[0] + offset, t[1] + offset, t[2] + offset];
            if flip_inner { [shifted[0], shifted[2], shifted[1]] } else { shifted }
        }));

        let combined = Mesh::new(verts, tris).unwrap();
        let repaired = combined.repair(0.0).unwrap();
        let vol = repaired.volume().unwrap();
        let inner_s = outer_s * inner_frac;
        let expected = outer_s.powi(3) - inner_s.powi(3);
        prop_assert!((vol - expected).abs() <= 1e-7 * expected, "vol={vol}, expected={expected}");
    }

    // Commit eefcd91d: BlockModel::at_elevation centers single-layer azimuth-only models
    // at z and leaves multi-layer or dipping/raking models unchanged.
    #[test]
    fn prop_block_model_at_elevation_levels_only_single_flat_layer(
        z_target in -500.0..500.0f64,
        az in 0.0..360.0f64,
        dip in 5.0..45.0f64,
        dz in 1.0..20.0f64,
    ) {
        let flat = Geometry {
            origin: [10.0, 20.0, 0.0],
            size: [5.0, 5.0, dz],
            count: [2, 2, 1],
            rotation: [az, 0.0, 0.0],
        };
        let bm = BlockModel::regular(flat, empty_rows(4)).unwrap();
        let leveled = bm.at_elevation(z_target);
        for c in leveled.centroids() {
            prop_assert!((c[2] - z_target).abs() < 1e-10);
        }

        let dipping = Geometry { rotation: [az, dip, 0.0], ..flat };
        let bm_dip = BlockModel::regular(dipping, empty_rows(4)).unwrap();
        prop_assert_eq!(bm_dip.at_elevation(z_target).geometry().origin, dipping.origin);

        let multi = Geometry { count: [2, 2, 2], ..flat };
        let bm_multi = BlockModel::regular(multi, empty_rows(8)).unwrap();
        prop_assert_eq!(bm_multi.at_elevation(z_target).geometry().origin, multi.origin);
    }

    // Commit d2d91465: azimuth is clockwise from North in rotation_matrix and block_frame,
    // and both frames are proper orthogonal matrices (det = +1).
    #[test]
    fn prop_rotation_azimuth_clockwise_from_north(
        az in -360.0..720.0f64,
        dip in -89.0..89.0f64,
        rake in -180.0..180.0f64,
    ) {
        let r = rotation_matrix(az, dip, rake);
        let bf = block_frame([az, dip, rake]);
        prop_assert!((r.determinant() - 1.0).abs() < 1e-10);
        prop_assert!((bf.determinant() - 1.0).abs() < 1e-10);
        prop_assert!((r * r.transpose() - nalgebra::Matrix3::identity()).norm() < 1e-10);
        prop_assert!((bf * bf.transpose() - nalgebra::Matrix3::identity()).norm() < 1e-10);

        let r_horiz = rotation_matrix(az, 0.0, 0.0);
        let major = r_horiz.row(0);
        let rad = az.to_radians();
        prop_assert!((major[0] - rad.sin()).abs() < 1e-10);
        prop_assert!((major[1] - rad.cos()).abs() < 1e-10);
        prop_assert!(major[2].abs() < 1e-10);
    }
}
