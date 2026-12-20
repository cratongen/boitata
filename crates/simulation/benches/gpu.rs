//! GPU vs CPU throughput benchmark for Turning Bands, Shared-Path SGS,
//! Shared-Path SIS, and SNESIM (reports realizations/s and M node-reals/s).

use std::time::Instant;

use arrow_array::{Float64Array, RecordBatch};
use boitata_core::{BlockModel, Geometry};
use estimation::Search;
use simulation::{
    ContinuousOptions, Keep, Lattice, SgsParams, SharedSgs, SisParams, Snesim, SnesimGpuMode,
    SnesimLocal, SnesimParams, TrainingImage, TurningBandsEnsemble, TurningBandsParams, bounds,
    sgs_shared, sgs_shared_gpu_summary, sis_shared, sis_shared_gpu_summary,
    turning_bands_gpu_summary,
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
}
