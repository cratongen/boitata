use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use boitata_core::Mesh;
use boitata_io::{DxfEntity, SegyOptions, read_geotiff, read_mesh, read_segy, write_mesh};
use proptest::prelude::*;

static COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempFile(PathBuf);

impl TempFile {
    fn new(ext: &str) -> Self {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "boitata_io_proptest_{}_{}.{ext}",
            std::process::id(),
            id
        ));
        Self(path)
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    // Commit f810185c: STL (ASCII and binary) and DXF readers weld -0.0 and +0.0 into
    // one vertex so closed solids stay closed with exact vertex count and volume.
    #[test]
    fn prop_mesh_io_welds_negative_and_positive_zero(
        sx in 1.0..20.0f64,
        sy in 1.0..20.0f64,
        sz in 1.0..20.0f64,
        neg_mask in 0u8..=255u8,
        use_ascii in any::<bool>(),
    ) {
        let z = |bit: u8| if (neg_mask >> bit) & 1 == 1 { -0.0 } else { 0.0 };
        let vertices = vec![
            [z(0), z(1), z(2)],
            [sx, z(3), z(4)],
            [sx, sy, z(5)],
            [z(6), sy, z(7)],
            [z(0), z(1), sz],
            [sx, z(3), sz],
            [sx, sy, sz],
            [z(6), sy, sz],
        ];
        let triangles = vec![
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
        ];
        let mesh = Mesh::new(vertices, triangles).unwrap();
        let expected_vol = sx * sy * sz;

        // Test STL round-trip (binary or ASCII) with signed-zero coordinates.
        let stl = TempFile::new("stl");
        write_mesh(&stl.0, &mesh, use_ascii, DxfEntity::Face3D).unwrap();
        let loaded = read_mesh(&stl.0).unwrap();
        prop_assert!(loaded.is_closed(), "STL solid opened on signed zero");
        prop_assert_eq!(loaded.vertices().len(), 8);
        prop_assert!((loaded.volume().unwrap() - expected_vol).abs() <= 1e-4 * expected_vol);

        // Also craft an ASCII STL directly mixing -0.0 and +0.0 on the same corner.
        let raw_stl = TempFile::new("stl");
        let text = format!(
            "solid s\n\
             facet normal 0 0 -1\nouter loop\nvertex -0.0 0.0 -0.0\nvertex {sx} {sy} 0.0\nvertex {sx} -0.0 0.0\nendloop\nendfacet\n\
             facet normal 0 0 -1\nouter loop\nvertex 0.0 -0.0 0.0\nvertex -0.0 {sy} -0.0\nvertex {sx} {sy} -0.0\nendloop\nendfacet\n\
             facet normal 0 0 1\nouter loop\nvertex 0.0 0.0 {sz}\nvertex {sx} 0.0 {sz}\nvertex {sx} {sy} {sz}\nendloop\nendfacet\n\
             facet normal 0 0 1\nouter loop\nvertex -0.0 -0.0 {sz}\nvertex {sx} {sy} {sz}\nvertex 0.0 {sy} {sz}\nendloop\nendfacet\n\
             facet normal 0 -1 0\nouter loop\nvertex 0.0 -0.0 0.0\nvertex {sx} 0.0 0.0\nvertex {sx} -0.0 {sz}\nendloop\nendfacet\n\
             facet normal 0 -1 0\nouter loop\nvertex -0.0 0.0 -0.0\nvertex {sx} 0.0 {sz}\nvertex 0.0 0.0 {sz}\nendloop\nendfacet\n\
             facet normal 0 1 0\nouter loop\nvertex {sx} {sy} 0.0\nvertex 0.0 {sy} 0.0\nvertex -0.0 {sy} {sz}\nendloop\nendfacet\n\
             facet normal 0 1 0\nouter loop\nvertex {sx} {sy} -0.0\nvertex 0.0 {sy} {sz}\nvertex {sx} {sy} {sz}\nendloop\nendfacet\n\
             facet normal -1 0 0\nouter loop\nvertex -0.0 0.0 0.0\nvertex 0.0 -0.0 {sz}\nvertex 0.0 {sy} {sz}\nendloop\nendfacet\n\
             facet normal -1 0 0\nouter loop\nvertex 0.0 0.0 -0.0\nvertex -0.0 {sy} {sz}\nvertex 0.0 {sy} -0.0\nendloop\nendfacet\n\
             facet normal 1 0 0\nouter loop\nvertex {sx} 0.0 0.0\nvertex {sx} {sy} 0.0\nvertex {sx} {sy} {sz}\nendloop\nendfacet\n\
             facet normal 1 0 0\nouter loop\nvertex {sx} -0.0 -0.0\nvertex {sx} {sy} {sz}\nvertex {sx} 0.0 {sz}\nendloop\nendfacet\n\
             endsolid s\n"
        );
        std::fs::write(&raw_stl.0, text).unwrap();
        let loaded_raw = read_mesh(&raw_stl.0).unwrap();
        prop_assert!(loaded_raw.is_closed(), "mixed -0.0/+0.0 ASCII STL opened");
        prop_assert_eq!(loaded_raw.vertices().len(), 8);
    }

    // Commit ee239762 (C3 & C4): PLY rejects negative/fractional/NaN list indices and
    // unbounded element counts (with or without properties) without panicking or OOMing.
    #[test]
    fn prop_ply_rejects_bad_indices_and_unbounded_headers(
        huge_count in 100_000usize..1_000_000_000usize,
        bad_idx in prop_oneof![
            Just("-1".to_string()),
            Just("1.5".to_string()),
            Just("nan".to_string()),
            Just("-3.7".to_string()),
        ],
    ) {
        // C3: invalid face vertex index (negative / fractional / NaN)
        let f_bad_idx = TempFile::new("ply");
        let content = format!(
            "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n\
             element face 1\nproperty list uchar float vertex_indices\nend_header\n\
             0 0 0\n1 0 0\n0 1 0\n3 0 1 {bad_idx}\n"
        );
        std::fs::write(&f_bad_idx.0, content).unwrap();
        prop_assert!(read_mesh(&f_bad_idx.0).is_err());

        // C4: element with huge count and no properties
        let f_empty_elem = TempFile::new("ply");
        let content = format!(
            "ply\nformat ascii 1.0\nelement bogus {huge_count}\nelement vertex 3\n\
             property float x\nproperty float y\nproperty float z\nend_header\n\
             0 0 0\n1 0 0\n0 1 0\n"
        );
        std::fs::write(&f_empty_elem.0, content).unwrap();
        prop_assert!(read_mesh(&f_empty_elem.0).is_err());

        // C4: declared vertex count far exceeding file bytes
        let f_huge_verts = TempFile::new("ply");
        let content = format!(
            "ply\nformat ascii 1.0\nelement vertex {huge_count}\n\
             property float x\nproperty float y\nproperty float z\nend_header\n\
             0 0 0\n"
        );
        std::fs::write(&f_huge_verts.0, content).unwrap();
        prop_assert!(read_mesh(&f_huge_verts.0).is_err());
    }

    // Commit ee239762 (C5): MSH rejects $NodeData component counts outside 1..=9.
    #[test]
    fn prop_msh_rejects_out_of_range_component_counts(
        components in prop_oneof![Just(0i64), 10i64..100_000i64, -100i64..0i64],
    ) {
        let f = TempFile::new("msh");
        let content = format!(
            "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n\
             $Nodes\n3\n1 0 0 0\n2 1 0 0\n3 0 1 0\n$EndNodes\n\
             $Elements\n1\n1 2 0 1 2 3\n$EndElements\n\
             $NodeData\n1\n\"bad\"\n1\n0.0\n3\n0\n{components}\n1\n1 0.0\n$EndNodeData\n"
        );
        std::fs::write(&f.0, content).unwrap();
        prop_assert!(read_mesh(&f.0).is_err());
    }

    // Commit ee239762 (C6): SEG-Y rejects sparse inline/crossline lattices (>100 positions
    // per trace) before allocating a huge dense cube.
    #[test]
    fn prop_segy_rejects_sparse_lattice(
        far_inline in 500i32..50_000i32,
        far_xline in 500i32..50_000i32,
    ) {
        let f = TempFile::new("sgy");
        let mut bytes = vec![0u8; 3600];
        // Binary header: sample interval (byte 3217-3218) = 4000 us, samples/trace (3221-3222) = 2, format (3225-3226) = 5 (IEEE f32)
        bytes[3216..3218].copy_from_slice(&4000i16.to_be_bytes());
        bytes[3220..3222].copy_from_slice(&2i16.to_be_bytes());
        bytes[3224..3226].copy_from_slice(&5i16.to_be_bytes());

        // Add 2 traces at (1, 1) and (far_inline, far_xline) -> >200k positions for 2 traces
        for &(il, xl, x, y) in &[(1i32, 1i32, 0i32, 0i32), (far_inline, far_xline, 1000, 1000)] {
            let mut hdr = [0u8; 240];
            hdr[180..184].copy_from_slice(&x.to_be_bytes());
            hdr[184..188].copy_from_slice(&y.to_be_bytes());
            hdr[188..192].copy_from_slice(&il.to_be_bytes());
            hdr[192..196].copy_from_slice(&xl.to_be_bytes());
            bytes.extend_from_slice(&hdr);
            bytes.extend_from_slice(&1.0f32.to_be_bytes());
            bytes.extend_from_slice(&2.0f32.to_be_bytes());
        }
        std::fs::write(&f.0, bytes).unwrap();
        prop_assert!(read_segy(&f.0, &SegyOptions::default()).is_err());
    }

    // Commit ee239762 (C7): GeoTIFF rejects headers declaring dimensions far exceeding
    // the file's stored image byte budget.
    #[test]
    fn prop_geotiff_rejects_unbounded_header_dimensions(
        width in 10_000u32..500_000u32,
        height in 10_000u32..500_000u32,
    ) {
        // Minimal little-endian classic TIFF claiming width x height uncompressed 32-bit float
        // with a 4-byte strip -> way over the 16 MiB budget.
        let f = TempFile::new("tif");
        let mut buf = Vec::new();
        buf.extend_from_slice(b"II"); // little endian
        buf.extend_from_slice(&42u16.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes()); // IFD offset = 8
        let entries: [(u16, u16, u32, u32); 8] = [
            (256, 4, 1, width),   // ImageWidth
            (257, 4, 1, height),  // ImageLength
            (258, 3, 1, 32),      // BitsPerSample = 32
            (259, 3, 1, 1),       // Compression = None
            (273, 4, 1, 8 + 2 + 8 * 12 + 4), // StripOffsets
            (277, 3, 1, 1),       // SamplesPerPixel = 1
            (278, 4, 1, height),  // RowsPerStrip
            (279, 4, 1, 4),       // StripByteCounts = 4
        ];
        buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (tag, typ, cnt, val) in entries {
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&typ.to_le_bytes());
            buf.extend_from_slice(&cnt.to_le_bytes());
            buf.extend_from_slice(&val.to_le_bytes());
        }
        buf.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0
        buf.extend_from_slice(&0.0f32.to_le_bytes()); // 4-byte strip payload
        std::fs::write(&f.0, buf).unwrap();
        prop_assert!(read_geotiff(&f.0, None).is_err());
    }
}
