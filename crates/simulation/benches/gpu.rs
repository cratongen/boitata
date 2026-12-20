//! GPU vs CPU throughput benchmark for Turning Bands, Shared-Path SGS,
//! Shared-Path SIS, and SNESIM (reports realizations/s and M node-reals/s).

use std::time::Instant;

use arrow_array::{Float64Array, RecordBatch};
use boitata_core::{BlockModel, Geometry};
use estimation::Search;
use simulation::{
    ContinuousOptions, Decorrelation, Dss, Keep, Lattice, PgsParams, Quilting, QuiltingParams,
    SgsParams, SharedSgs, SisParams, Snesim, SnesimGpuMode, SnesimLocal, SnesimParams,
    TrainingImage, TruncationRule, TurningBandsEnsemble, TurningBandsParams, bounds,
    multivariate_gpu_summary, pgs_gpu_summary, sgs_shared, sgs_shared_gpu_summary, sis_shared,
    sis_shared_gpu_summary, turning_bands_gpu_summary,
};
use std::sync::Arc;
use variogram::{Model, Variogram};

fn report(name: &str, nodes: usize, n: usize, secs: f64, checksum: f64) {
    let rps = n as f64 / secs;
    let mnrps = (nodes as f64 * n as f64) / (secs * 1e6);
    println!(
        "{name:<36} | {nodes:>8} nodes x {n:>5} reals | {secs:7.3} s | {rps:9.1} real/s | {mnrps:8.1} M node-real/s | chk={checksum:.4}"
    );
}

fn bench_turning_bands(nodes_xy: usize, n_gpu: usize, n_cpu: usize) {
    let data: Vec<_> = (0..500)
        .map(|i| {
            (
                ((i * 7919) % 1000) as f64 * 0.2,
                ((i * 104_729) % 1000) as f64 * 0.2,
                0.0,
            )
        })
        .collect();
    let vals: Vec<f64> = data
        .iter()
        .map(|p| 2.0 + (p.0 / 30.0).sin() + 0.5 * (p.1 / 40.0).cos())
        .collect();
    let grid: Vec<_> = (0..nodes_xy * nodes_xy)
        .map(|i| {
            (
                (i % nodes_xy) as f64 * (200.0 / nodes_xy as f64),
                (i / nodes_xy) as f64 * (200.0 / nodes_xy as f64),
                0.0,
            )
        })
        .collect();
    let vg = Variogram {
        nugget: 0.08,
        ..Variogram::single(Model::Spherical, 0.92, 40.0)
    };
    let params = TurningBandsParams {
        n_bands: 300,
        seed: 1,
        search: Search {
            min_samples: 1,
            max_samples: 24,
            radius: 60.0,
            ..Default::default()
        },
        ..Default::default()
    };
    let opts = ContinuousOptions {
        cutoffs: vec![2.0],
        ..Default::default()
    };

    // Warmup GPU pipelines.
    let _ = turning_bands_gpu_summary(
        &data, &vals, None, None, None, &grid, None, &vg, &params, 16, &opts,
    )
    .unwrap();

    let t0 = Instant::now();
    let gpu = turning_bands_gpu_summary(
        &data, &vals, None, None, None, &grid, None, &vg, &params, n_gpu, &opts,
    )
    .unwrap();
    let gpu_s = t0.elapsed().as_secs_f64();
    let chk_g: f64 = gpu.mean.iter().sum::<f64>() / grid.len() as f64;
    report("TurningBands (GPU)", grid.len(), n_gpu, gpu_s, chk_g);

    let (lo, hi) = bounds(&grid);
    let t0 = Instant::now();
    let cpu = TurningBandsEnsemble::new(
        &data, &vals, None, None, None, None, lo, hi, &vg, &params, n_cpu,
    )
    .unwrap()
    .summary(&grid, None, None, &opts)
    .unwrap();
    let cpu_s = t0.elapsed().as_secs_f64();
    let chk_c: f64 = cpu.mean.iter().sum::<f64>() / grid.len() as f64;
    report("TurningBands (CPU)", grid.len(), n_cpu, cpu_s, chk_c);
}

fn bench_sgs_sis(side: usize, n_gpu: usize, n_cpu: usize) {
    let geom = Geometry {
        origin: [0.0; 3],
        size: [2.0, 2.0, 1.0],
        count: [side, side, 1],
        rotation: [0.0; 3],
    };
    let lattice = Lattice::regular(geom);
    let data: Vec<_> = (0..300)
        .map(|i| lattice.location((i * 7919) % lattice.len()))
        .collect();
    let vals: Vec<f64> = data
        .iter()
        .map(|p| 3.0 + (p.0 / 30.0).sin() + 0.5 * (p.1 / 40.0).cos())
        .collect();
    let cats: Vec<usize> = (0..data.len()).map(|i| i % 3).collect();
    let vg = Variogram {
        nugget: 0.05,
        ..Variogram::single(Model::Spherical, 0.95, 35.0)
    };
    let search = [Search {
        min_samples: 1,
        max_samples: 20,
        radius: 50.0,
        ..Default::default()
    }];
    let shared = SharedSgs {
        lattice: &lattice,
        search: &search,
        levels: None,
        seed: 7,
    };
    let opts = ContinuousOptions {
        cutoffs: vec![3.0],
        ..Default::default()
    };

    let _ = sgs_shared_gpu_summary(
        &data, &vals, None, None, None, &vg, &shared, 16, None, None, &opts, 0,
    )
    .unwrap();

    let t0 = Instant::now();
    let gpu = sgs_shared_gpu_summary(
        &data, &vals, None, None, None, &vg, &shared, n_gpu, None, None, &opts, 0,
    )
    .unwrap();
    let gpu_s = t0.elapsed().as_secs_f64();
    let chk_g: f64 = gpu.mean.iter().sum::<f64>() / lattice.len() as f64;
    report("SGS shared (GPU)", lattice.len(), n_gpu, gpu_s, chk_g);

    let t0 = Instant::now();
    let cpu = sgs_shared(
        &data,
        &vals,
        None,
        None,
        None,
        None,
        &vg,
        &shared,
        0..n_cpu,
        None,
        None,
    )
    .unwrap();
    let chk_c: f64 = cpu.realization(0).iter().sum::<f64>() / lattice.len() as f64;
    let cpu_s = t0.elapsed().as_secs_f64();
    report("SGS shared (CPU)", lattice.len(), n_cpu, cpu_s, chk_c);

    let vgs = vec![vg.clone(), vg.clone(), vg];
    let _ = sis_shared_gpu_summary(
        &data,
        &cats,
        None,
        3,
        &vgs,
        None,
        &shared,
        16,
        &Keep::None,
        0,
    )
    .unwrap();

    let t0 = Instant::now();
    let gpu_sis = sis_shared_gpu_summary(
        &data,
        &cats,
        None,
        3,
        &vgs,
        None,
        &shared,
        n_gpu,
        &Keep::None,
        0,
    )
    .unwrap();
    let gpu_s = t0.elapsed().as_secs_f64();
    let chk_g: f64 = gpu_sis.probabilities[1].iter().sum::<f64>() / lattice.len() as f64;
    report("SIS shared (GPU)", lattice.len(), n_gpu, gpu_s, chk_g);

    let t0 = Instant::now();
    let cpu_sis = sis_shared(&data, &cats, None, 3, &vgs, None, &shared, 0..n_cpu).unwrap();
    let chk_c: f64 =
        cpu_sis.realization(0).iter().filter(|&&c| c == 1).count() as f64 / lattice.len() as f64;
    let cpu_s = t0.elapsed().as_secs_f64();
    report("SIS shared (CPU)", lattice.len(), n_cpu, cpu_s, chk_c);

    let _ = (
        SgsParams {
            search: search.to_vec(),
            seed: 1,
        },
        SisParams {
            search: search[0].clone(),
            seed: 1,
        },
    );
}

fn bench_snesim(side: usize, n_gpu: usize, n_cpu: usize) {
    let ti_side = 100usize;
    let vals: Vec<f64> = (0..ti_side * ti_side)
        .map(|p| {
            let (x, y) = ((p % ti_side) as f64, (p / ti_side) as f64);
            let channel = (y / 24.0).floor();
            let wave = 5.0 * (x * std::f64::consts::TAU / 50.0 + 2.0 * channel).sin();
            let center = (channel + 0.5) * 24.0 + wave;
            f64::from(u8::from((y - center).abs() < 3.0))
        })
        .collect();
    let ti_geom = Geometry {
        origin: [0.0; 3],
        size: [1.0; 3],
        count: [ti_side, ti_side, 1],
        rotation: [0.0; 3],
    };
    let batch =
        RecordBatch::try_from_iter([("v", Arc::new(Float64Array::from(vals)) as _)]).unwrap();
    let ti =
        TrainingImage::categorical(&BlockModel::regular(ti_geom, batch).unwrap(), "v").unwrap();
    let params = SnesimParams {
        template_size: 24,
        n_levels: 2,
        min_replicates: 10,
        ..Default::default()
    };
    let snesim = Snesim::new(ti, params).unwrap();
    let lattice = Lattice::regular(Geometry {
        origin: [0.0; 3],
        size: [1.0; 3],
        count: [side, side, 1],
        rotation: [0.0; 3],
    });

    // Warmup GPU pipelines.
    let _ = snesim
        .simulate_gpu(
            &lattice,
            None,
            None,
            SnesimLocal::default(),
            16,
            1,
            &Keep::None,
            0,
            SnesimGpuMode::Wave,
            1,
        )
        .unwrap();

    let t0 = Instant::now();
    let gpu = snesim
        .simulate_gpu(
            &lattice,
            None,
            None,
            SnesimLocal::default(),
            n_gpu,
            1,
            &Keep::None,
            0,
            SnesimGpuMode::Wave,
            1,
        )
        .unwrap();
    let gpu_s = t0.elapsed().as_secs_f64();
    let chk_g: f64 = gpu.probabilities[1].iter().sum::<f64>() / lattice.len() as f64;
    report("SNESIM wave (GPU)", lattice.len(), n_gpu, gpu_s, chk_g);

    let t0 = Instant::now();
    let cpu = snesim
        .simulate(
            &lattice,
            None,
            None,
            SnesimLocal::default(),
            n_cpu,
            1,
            &Keep::None,
            0,
        )
        .unwrap();
    let cpu_s = t0.elapsed().as_secs_f64();
    let chk_c: f64 = cpu.probabilities[1].iter().sum::<f64>() / lattice.len() as f64;
    report("SNESIM (CPU)", lattice.len(), n_cpu, cpu_s, chk_c);
}

fn bench_phase4() {
    // 1. Plurigaussian (100x100 = 10k nodes, 200 datums, 1 latent field)
    let side = 100usize;
    let data: Vec<_> = (0..150)
        .map(|i| {
            (
                ((i * 7919) % 1000) as f64 * 0.2,
                ((i * 104_729) % 1000) as f64 * 0.2,
                0.0,
            )
        })
        .collect();
    let facies: Vec<usize> = data.iter().enumerate().map(|(i, _)| i % 3).collect();
    let grid: Vec<_> = (0..side * side)
        .map(|i| ((i % side) as f64 * 2.0, (i / side) as f64 * 2.0, 0.0))
        .collect();
    let vg = Variogram {
        nugget: 0.05,
        ..Variogram::single(Model::Spherical, 0.95, 35.0)
    };
    let rule = TruncationRule::from_proportions(&[0.35, 0.35, 0.30]);
    let pgs_params = PgsParams {
        seed: 1,
        ..Default::default()
    };
    let vgs = vec![vg.clone()];
    let _ = pgs_gpu_summary(
        &data,
        &facies,
        &grid,
        &vgs,
        &rule,
        3,
        &pgs_params,
        16,
        &Keep::None,
        0,
    )
    .unwrap();
    let t0 = Instant::now();
    let pgs_gpu = pgs_gpu_summary(
        &data,
        &facies,
        &grid,
        &vgs,
        &rule,
        3,
        &pgs_params,
        500,
        &Keep::None,
        0,
    )
    .unwrap();
    let gpu_s = t0.elapsed().as_secs_f64();
    let chk_g: f64 = pgs_gpu.probabilities[1].iter().sum::<f64>() / grid.len() as f64;
    report("PGS (GPU)", grid.len(), 500, gpu_s, chk_g);

    let t0 = Instant::now();
    let prepared =
        simulation::pgs::LatentFields::new(&data, &grid, &vgs, &pgs_params.bands).unwrap();
    let mut chk_c = 0.0;
    for k in 0..32u64 {
        let p = PgsParams {
            seed: boitata_core::rng::realization_seed(1, k),
            ..pgs_params.clone()
        };
        let r = prepared.categories(&facies, &grid, &rule, &p).unwrap();
        chk_c += r.iter().filter(|&&c| c == 1).count() as f64 / grid.len() as f64;
    }
    let cpu_s = t0.elapsed().as_secs_f64();
    report("PGS (CPU)", grid.len(), 32, cpu_s, chk_c / 32.0);

    // 2. Shared-Path DSS (100x100 = 10k nodes)
    let geom = Geometry {
        origin: [0.0; 3],
        size: [2.0, 2.0, 1.0],
        count: [side, side, 1],
        rotation: [0.0; 3],
    };
    let lattice = Lattice::regular(geom);
    let d_locs: Vec<_> = (0..250)
        .map(|i| lattice.location((i * 7919) % lattice.len()))
        .collect();
    let d_vals: Vec<f64> = d_locs
        .iter()
        .map(|p| (1.0 + 0.4 * (p.0 / 30.0).sin() + 0.3 * (p.1 / 40.0).cos()).exp())
        .collect();
    let search = [Search {
        min_samples: 1,
        max_samples: 16,
        radius: 50.0,
        ..Default::default()
    }];
    let shared = SharedSgs {
        lattice: &lattice,
        search: &search,
        levels: None,
        seed: 7,
    };
    let dss = Dss::new(&d_locs, &d_vals, None, None, None, None, &vg).unwrap();
    let opts = ContinuousOptions {
        cutoffs: vec![2.5],
        ..Default::default()
    };
    let _ = dss.simulate_shared_gpu(&shared, 16, &opts, 0).unwrap();
    let t0 = Instant::now();
    let dss_gpu = dss.simulate_shared_gpu(&shared, 1000, &opts, 0).unwrap();
    let gpu_s = t0.elapsed().as_secs_f64();
    let chk_g: f64 = dss_gpu.mean.iter().sum::<f64>() / lattice.len() as f64;
    report("DSS shared (GPU)", lattice.len(), 1000, gpu_s, chk_g);

    let t0 = Instant::now();
    let dss_cpu = dss.simulate_shared(&shared, 0..64).unwrap();
    let cpu_s = t0.elapsed().as_secs_f64();
    let chk_c: f64 = dss_cpu.realization(0).iter().sum::<f64>() / lattice.len() as f64;
    report("DSS shared (CPU)", lattice.len(), 64, cpu_s, chk_c);

    // 3. Multivariate PCA (2 vars, 200x200 = 40k nodes)
    let mv_side = 200usize;
    let mv_grid: Vec<_> = (0..mv_side * mv_side)
        .map(|i| ((i % mv_side) as f64, (i / mv_side) as f64, 0.0))
        .collect();
    let v0: Vec<f64> = data
        .iter()
        .map(|p| 2.0 + (p.0 / 30.0).sin() + 0.4 * (p.1 / 40.0).cos())
        .collect();
    let v1: Vec<f64> = data
        .iter()
        .zip(&v0)
        .map(|(p, &a)| 5.0 + 1.8 * a + 0.3 * (p.0 * 0.1).cos())
        .collect();
    let rows: Vec<Vec<f64>> = v0.iter().zip(&v1).map(|(&a, &b)| vec![a, b]).collect();
    let pca = transforms::Pca::fit(&rows, None, true).unwrap();
    let decor = Decorrelation::Pca(pca);
    let frows = decor.forward(&rows);
    let fcols: Vec<Vec<f64>> = (0..2)
        .map(|j| frows.iter().map(|r| r[j]).collect())
        .collect();
    let tb_params = TurningBandsParams {
        n_bands: 300,
        seed: 1,
        search: Search {
            min_samples: 1,
            max_samples: 20,
            radius: 60.0,
            ..Default::default()
        },
        ..Default::default()
    };
    let specs = [(&vg, &tb_params), (&vg, &tb_params)];
    let _ = multivariate_gpu_summary(
        &data, &fcols, None, None, &mv_grid, &specs, &decor, 16, 1, &opts, 0,
    )
    .unwrap();
    let t0 = Instant::now();
    let mv_gpu = multivariate_gpu_summary(
        &data, &fcols, None, None, &mv_grid, &specs, &decor, 500, 1, &opts, 0,
    )
    .unwrap();
    let gpu_s = t0.elapsed().as_secs_f64();
    let chk_g: f64 = mv_gpu[0].mean.iter().sum::<f64>() / mv_grid.len() as f64;
    report(
        "Multivariate PCA 2v (GPU)",
        mv_grid.len(),
        500,
        gpu_s,
        chk_g,
    );

    let (lo, hi) = bounds(&mv_grid);
    let t0 = Instant::now();
    let mut chk_c = 0.0;
    let f0 = TurningBandsEnsemble::new(
        &data, &fcols[0], None, None, None, None, lo, hi, &vg, &tb_params, 32,
    )
    .unwrap()
    .realizations(0..32, &mv_grid, |_| None, None)
    .unwrap();
    let f1 = TurningBandsEnsemble::new(
        &data, &fcols[1], None, None, None, None, lo, hi, &vg, &tb_params, 32,
    )
    .unwrap()
    .realizations(0..32, &mv_grid, |_| None, None)
    .unwrap();
    for k in 0..32 {
        let joined: Vec<Vec<f64>> = f0[k]
            .iter()
            .zip(&f1[k])
            .map(|(&a, &b)| vec![a, b])
            .collect();
        let back = decor.back(&joined);
        chk_c += back.iter().map(|r| r[0]).sum::<f64>() / mv_grid.len() as f64;
    }
    let cpu_s = t0.elapsed().as_secs_f64();
    report(
        "Multivariate PCA 2v (CPU)",
        mv_grid.len(),
        32,
        cpu_s,
        chk_c / 32.0,
    );

    // 4. Image Quilting (128x128 TI, 80x80 grid, 24x24 patch)
    let ti_side = 128usize;
    let ti_vals: Vec<f64> = (0..ti_side * ti_side)
        .map(|p| {
            let (x, y) = ((p % ti_side) as f64, (p / ti_side) as f64);
            let c = 6.0 * (x / 9.0).sin();
            f64::from(u8::from((y - c).rem_euclid(18.0) < 5.0))
        })
        .collect();
    let ti_geom = Geometry {
        origin: [0.0; 3],
        size: [1.0; 3],
        count: [ti_side, ti_side, 1],
        rotation: [0.0; 3],
    };
    let batch =
        RecordBatch::try_from_iter([("v", Arc::new(Float64Array::from(ti_vals)) as _)]).unwrap();
    let ti =
        TrainingImage::categorical(&BlockModel::regular(ti_geom, batch).unwrap(), "v").unwrap();
    let q_lattice = Lattice::regular(Geometry {
        origin: [0.0; 3],
        size: [1.0; 3],
        count: [80, 80, 1],
        rotation: [0.0; 3],
    });
    let q_params = QuiltingParams {
        patch_size: [24, 24, 1],
        overlap: Some([6, 6, 1]),
        n_best: 10,
        ..Default::default()
    };
    let q_cpu = Quilting::new(&ti, &q_lattice, &[], &q_params).unwrap();
    let q_gpu = q_cpu.clone().with_gpu().unwrap();
    let _ = q_gpu.simulate(0);

    let t0 = Instant::now();
    let mut chk_g = 0.0;
    for k in 0..32u64 {
        let r = q_gpu.simulate(k);
        chk_g += r.values.iter().sum::<f64>() / q_lattice.len() as f64;
    }
    let gpu_s = t0.elapsed().as_secs_f64();
    report(
        "ImageQuilting 2D (GPU)",
        q_lattice.len(),
        32,
        gpu_s,
        chk_g / 32.0,
    );

    let t0 = Instant::now();
    let mut chk_c = 0.0;
    for k in 0..32u64 {
        let r = q_cpu.simulate(k);
        chk_c += r.values.iter().sum::<f64>() / q_lattice.len() as f64;
    }
    let cpu_s = t0.elapsed().as_secs_f64();
    report(
        "ImageQuilting 2D (CPU)",
        q_lattice.len(),
        32,
        cpu_s,
        chk_c / 32.0,
    );
}

fn main() {
    if let Some(info) = simulation::gpu_info() {
        println!(
            "GPU: {} ({}, {}, max_binding={} MB)",
            info.name,
            info.backend,
            info.device_type,
            info.max_storage_buffer_binding_size >> 20
        );
    } else {
        println!("No GPU adapter found.");
        return;
    }
    bench_turning_bands(200, 1000, 64);
    bench_sgs_sis(100, 1000, 64);
    bench_snesim(100, 1000, 32);
    bench_phase4();
}
