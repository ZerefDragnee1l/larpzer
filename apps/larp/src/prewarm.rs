//! Headless pre-launch shader and D3D12 pipeline prewarming (`larp prewarm`).

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, mpsc};
use std::time::Instant;

use anyhow::Result;
use larp_shader::{Container, FourCC};

use crate::shader::{MAX_FILE, sources};

#[derive(Debug, Default, PartialEq, Eq)]
struct ScanStats {
    containers: usize,
    cached: usize,
    translated: usize,
    skipped: usize,
}

pub fn run(cfg: larp_core::Config, jobs: Option<usize>, scan: Vec<PathBuf>) -> Result<()> {
    let pipelines = cfg.cache_subdir("pipelines")?;
    larp_hle::modules::d3d12x::use_shader_cache(cfg.cache_subdir("shaders")?, pipelines);
    larp_hle::modules::d3d12x::shader_replace::open().map_err(anyhow::Error::msg)?;

    if !scan.is_empty() {
        for path in &scan {
            anyhow::ensure!(path.exists(), "scan path does not exist: {}", path.display());
        }
        larp_hle::modules::d3d12x::init_headless().map_err(anyhow::Error::msg)?;
        let began = Instant::now();
        let stats = scan_shaders(&scan, jobs, &larp_hle::modules::d3d12x::prewarm_shader)?;
        println!(
            "shaders        {} unique containers ({} cached, {} translated, {} skipped) in {:.2}s",
            stats.containers,
            stats.cached,
            stats.translated,
            stats.skipped,
            began.elapsed().as_secs_f64(),
        );
    }

    let report = larp_hle::modules::d3d12x::prewarm_catalog(jobs).map_err(anyhow::Error::msg)?;
    if report.listed == 0 {
        println!(
            "pipelines      0 listed: {} does not exist yet.\n\
             Run the game once (`larp run <game_exe> --execute`) to the main menu/world \
             to capture its pipeline catalog, then run `larp prewarm` to pre-compile \
             all pipelines offline before launching.",
            cfg.cache_dir.join("pipelines").join("created-pipelines.bin").display()
        );
    } else {
        println!(
            "pipelines      {} listed: {} compiled, {} cached, {} skipped in {:.2}s",
            report.listed,
            report.compiled,
            report.cached,
            report.skipped,
            report.elapsed_ms as f64 / 1000.0
        );
    }
    Ok(())
}

/// Walks `paths`, extracts unique DXIL shader containers, and warms them in parallel via `warm`.
fn scan_shaders(
    paths: &[PathBuf],
    jobs: Option<usize>,
    warm: &(impl Fn(&[u8]) -> Result<bool, String> + Sync),
) -> Result<ScanStats> {
    for path in paths {
        anyhow::ensure!(path.exists(), "scan path does not exist: {}", path.display());
    }
    let threads = jobs
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()))
        .clamp(1, 64);

    let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(threads * 8);
    let rx = Mutex::new(rx);
    let containers = AtomicUsize::new(0);
    let cached = AtomicUsize::new(0);
    let translated = AtomicUsize::new(0);
    let skipped = AtomicUsize::new(0);

    std::thread::scope(|s| {
        for i in 0..threads {
            let rx = &rx;
            let cached = &cached;
            let translated = &translated;
            let skipped = &skipped;
            s.spawn(move || {
                if larp_tracy::ON {
                    larp_tracy::thread_name(&format!("larp-prewarm-shader-{i}"));
                }
                loop {
                    let item = {
                        let guard = rx.lock().unwrap_or_else(|e| e.into_inner());
                        guard.recv()
                    };
                    let Ok(bytes) = item else { break };
                    match warm(&bytes) {
                        Ok(true) => {
                            cached.fetch_add(1, Ordering::Relaxed);
                        }
                        Ok(false) => {
                            translated.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(_) => {
                            skipped.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            });
        }

        let mut seen = HashSet::new();
        for root in paths {
            for entry in walkdir::WalkDir::new(root).into_iter().filter_map(Result::ok) {
                if !entry.file_type().is_file() || entry.metadata().map_or(0, |m| m.len()) > MAX_FILE {
                    continue;
                }
                let Ok(data) = std::fs::read(entry.path()) else {
                    continue;
                };
                for source in sources(&data) {
                    let Some(bytes) = source.bytes() else {
                        skipped.fetch_add(1, Ordering::Relaxed);
                        continue;
                    };
                    let Ok(container) = Container::parse(&bytes) else {
                        continue;
                    };
                    if container.part(FourCC::DXIL).is_none() {
                        continue;
                    }
                    if !seen.insert(blake3::hash(&bytes)) {
                        continue;
                    }
                    containers.fetch_add(1, Ordering::Relaxed);
                    if tx.send(bytes.into_owned()).is_err() {
                        break;
                    }
                }
            }
        }
        drop(tx);
    });

    Ok(ScanStats {
        containers: containers.load(Ordering::Relaxed),
        cached: cached.load(Ordering::Relaxed),
        translated: translated.load(Ordering::Relaxed),
        skipped: skipped.load(Ordering::Relaxed),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_dxbc(parts: &[(FourCC, &[u8])]) -> Vec<u8> {
        let header = 0x20usize;
        let table = header + 4 * parts.len();
        let mut out = vec![0u8; table];
        out[0..4].copy_from_slice(b"DXBC");
        out[0x14..0x16].copy_from_slice(&1u16.to_le_bytes());
        out[0x16..0x18].copy_from_slice(&0u16.to_le_bytes());
        out[0x1c..0x20].copy_from_slice(&(parts.len() as u32).to_le_bytes());
        for (i, (fourcc, body)) in parts.iter().enumerate() {
            let offset = out.len() as u32;
            out[header + 4 * i..header + 4 * (i + 1)].copy_from_slice(&offset.to_le_bytes());
            out.extend_from_slice(&fourcc.0);
            out.extend_from_slice(&(body.len() as u32).to_le_bytes());
            out.extend_from_slice(body);
        }
        let total = out.len() as u32;
        out[0x18..0x1c].copy_from_slice(&total.to_le_bytes());
        out
    }

    #[test]
    fn scan_shaders_deduplicates_filters_non_dxil_and_tallies_results() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("larp-prewarm-scan-{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        let dxil_a = synthetic_dxbc(&[(FourCC::DXIL, b"shader_a")]);
        let dxil_b = synthetic_dxbc(&[(FourCC::DXIL, b"shader_b")]);
        let dxil_bad = synthetic_dxbc(&[(FourCC::DXIL, b"shader_bad")]);
        let sm5_only = synthetic_dxbc(&[(FourCC(*b"SHDR"), b"legacy")]);

        // Put duplicate dxil_a across two files alongside sm5_only and dxil_bad.
        let mut file1 = Vec::new();
        file1.extend_from_slice(&dxil_a);
        file1.extend_from_slice(&sm5_only);
        file1.extend_from_slice(&dxil_b);
        std::fs::write(dir.join("one.bin"), &file1).unwrap();

        let mut file2 = Vec::new();
        file2.extend_from_slice(&dxil_a);
        file2.extend_from_slice(&dxil_bad);
        std::fs::write(dir.join("two.bin"), &file2).unwrap();

        let stats = scan_shaders(&[dir.clone()], Some(2), &|bytes| {
            if bytes == dxil_a.as_slice() {
                Ok(true)
            } else if bytes == dxil_b.as_slice() {
                Ok(false)
            } else {
                Err("unsupported".to_owned())
            }
        })
        .unwrap();

        std::fs::remove_dir_all(&dir).unwrap();

        assert_eq!(
            stats,
            ScanStats {
                containers: 3,
                cached: 1,
                translated: 1,
                skipped: 1,
            }
        );
    }

    #[test]
    fn scan_shaders_rejects_missing_path() {
        let missing = std::env::temp_dir().join("larp-prewarm-definitely-missing-path-xyz");
        let err = scan_shaders(&[missing], Some(1), &|_| Ok(true)).unwrap_err();
        assert!(err.to_string().contains("scan path does not exist"));
    }
}
