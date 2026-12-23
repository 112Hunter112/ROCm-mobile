//! nooksctl: userspace companion of the nooks_ledger kernel module.

mod capture;
mod ledger;
mod report;
mod truth;

use std::collections::BTreeMap;
use std::path::Path;
use std::process::ExitCode;
use std::{env, fs};

const OBJECTS: &str = "/sys/kernel/debug/nooks_ledger/objects";
const LEDGER: &str = "/sys/kernel/debug/nooks_ledger";
const USAGE: &str = "\
usage:
  nooksctl summary [FILE]   tracked GPU state per process
  nooksctl check            compare tracked VRAM with the kernel's own numbers
  nooksctl diff OLD NEW     objects created and destroyed between two snapshots
  nooksctl record FILE COUNT GAP_MS   save a private capture with at least two samples
  nooksctl report FILE       analyze object changes, hook rates and reset windows

FILE, OLD and NEW are saved copies of the module's objects file:
  sudo cat /sys/kernel/debug/nooks_ledger/objects > before.tsv
Reading the live file needs root.";

fn load(path: &str) -> Result<Vec<ledger::Object>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    ledger::parse(&text).map_err(|e| format!("{path}: {e}"))
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / (1 << 20) as f64
}

fn counts(c: &BTreeMap<String, u64>) -> String {
    c.iter()
        .map(|(k, n)| format!("{k}={n}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn summary(path: &str) -> Result<(), String> {
    println!(
        "{:>7}  {:>10}  {:>10}  {:<16} objects",
        "tgid", "vram MiB", "gtt MiB", "process"
    );
    for (tgid, p) in ledger::by_process(&load(path)?) {
        println!(
            "{tgid:>7}  {:>10.1}  {:>10.1}  {:<16} {}",
            mib(p.vram),
            mib(p.gtt),
            p.comm,
            counts(&p.counts)
        );
    }
    Ok(())
}

fn check() -> Result<(), String> {
    let mut compared = 0;
    println!(
        "{:>7}  {:<16} {:<4} {:>12} {:>12} {:>8}",
        "tgid", "process", "path", "ledger MiB", "kernel MiB", "seen"
    );
    for (tgid, p) in ledger::by_process(&load(OBJECTS)?) {
        let rows = [
            ("drm", p.drm_vram, truth::drm_vram(Path::new("/proc"), tgid)),
            ("kfd", p.kfd_vram, truth::kfd_vram(Path::new("/sys"), tgid)),
        ];
        for (path, ours, kernel) in rows {
            let Some(kernel) = kernel else { continue };
            if ours == 0 && kernel == 0 {
                continue;
            }
            let seen = match kernel {
                0 => "-".into(),
                k => format!("{:.1}%", 100.0 * ours as f64 / k as f64),
            };
            compared += 1;
            println!(
                "{tgid:>7}  {:<16} {path:<4} {:>12.1} {:>12.1} {seen:>8}",
                p.comm,
                mib(ours),
                mib(kernel)
            );
        }
    }
    if compared == 0 {
        println!("No comparable VRAM rows. Coverage is unavailable.");
        return Ok(());
    }
    println!(
        "\nBuffers made before module load, imported or created internally can reduce coverage."
    );
    println!("Both sides are read at slightly different times, so busy processes wobble.");
    Ok(())
}

fn diff(old: &str, new: &str) -> Result<(), String> {
    let (old, new) = (load(old)?, load(new)?);
    let (added, gone) = ledger::diff(&old, &new);
    for (sign, list) in [('+', &added), ('-', &gone)] {
        for o in list {
            println!(
                "{sign} {:<8} {:>7} {:<16} key={:#x} a={:#x} b={:#x}",
                o.kind, o.tgid, o.comm, o.key, o.a, o.b
            );
        }
    }
    println!(
        "{} created, {} gone, {} live",
        added.len(),
        gone.len(),
        new.len()
    );
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let result = match args[..] {
        ["summary"] => summary(OBJECTS),
        ["summary", file] => summary(file),
        ["check"] => check(),
        ["diff", old, new] => diff(old, new),
        ["record", path, count, gap] => {
            capture::record(Path::new(LEDGER), Path::new(path), count, gap)
        }
        ["report", path] => capture::open(Path::new(path))
            .and_then(report::analyze)
            .map(|summary| print!("{summary}")),
        _ => {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("nooksctl: {e}");
            ExitCode::FAILURE
        }
    }
}
