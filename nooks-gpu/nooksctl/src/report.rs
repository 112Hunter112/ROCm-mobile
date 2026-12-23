//! Sampled lower bounds and reset observations, not assertions of causation.
use crate::capture::{self, Sample, Stats};
use crate::ledger;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io::BufRead;

#[cfg(test)]
#[path = "report_tests.rs"]
mod tests;

#[derive(Default)]
struct Process {
    name: String,
    vram: u64,
    gtt: u64,
    peak: usize,
    created: u64,
    gone: u64,
}

#[derive(Default)]
struct Changes {
    before: u64,
    gone: u64,
    added: u64,
    gone_vram: u64,
}

#[derive(Default)]
struct Report {
    samples: u64,
    max_read_ns: u64,
    peak: usize,
    processes: BTreeMap<u32, Process>,
    ages: [u64; 5],
    issues: BTreeSet<String>,
    resets: u64,
    reset_text: String,
    previous: Option<Sample>,
    initial: Option<Stats>,
}

impl Report {
    fn add(&mut self, sample: Sample) -> Result<(), String> {
        if let Some(prev) = &self.previous {
            sample.follows(prev)?;
            validate_counters(&prev.stats, &sample.stats)?;
            let (added, gone) = ledger::diff(&prev.objects, &sample.objects);
            let mut changes = BTreeMap::<u32, Changes>::new();
            for o in &prev.objects {
                changes.entry(o.tgid).or_default().before += 1;
            }
            for obj in added {
                self.processes.entry(obj.tgid).or_default().created += 1;
                changes.entry(obj.tgid).or_default().added += 1;
            }
            for obj in gone {
                self.processes.entry(obj.tgid).or_default().gone += 1;
                let c = changes.entry(obj.tgid).or_default();
                c.gone += 1;
                c.gone_vram += obj.vram();
                // Age at the last sighting is a lower bound on lifetime.
                let bucket = [10, 100, 1_000, 10_000].partition_point(|&x| x <= obj.age_ms);
                self.ages[bucket] += 1;
            }
            let mut next = prev.resets.last().map_or(0, |r| r.seq.saturating_add(1));
            if sample.resets.last().map(|r| r.seq) < prev.resets.last().map(|r| r.seq) {
                return Err("reset sequence went backwards".into());
            }
            let mut seen = false;
            for reset in &sample.resets {
                if reset.seq < next {
                    if !prev.resets.contains(reset) {
                        return Err("reset history changed".into());
                    }
                    continue;
                }
                if reset.seq > next {
                    self.issues
                        .insert("reset ring overflow, some events unavailable".into());
                }
                if reset.time_ns < prev.start_ns {
                    return Err("new reset predates the previous sample".into());
                }
                next = reset.seq.checked_add(1).ok_or("reset sequence overflow")?;
                let overlap = reset.time_ns <= prev.time() || reset.time_ns >= sample.start_ns;
                self.resets += 1;
                writeln!(
                    self.reset_text,
                    "event seq={} source={} t_ns={} reporter={} live={} overlaps_read={}",
                    reset.seq, reset.source, reset.time_ns, reset.tgid, reset.live, overlap
                )
                .unwrap();
                seen = true;
            }
            if seen {
                // Several events can share a sample interval. Account for the
                // observed changes once, not once per notification.
                writeln!(
                    self.reset_text,
                    "window {}..{} ns",
                    prev.time(),
                    sample.time()
                )
                .unwrap();
                writeln!(
                    self.reset_text,
                    "tgid\tbefore\tretained\tgone\tadded\tgone_vram_bytes"
                )
                .unwrap();
                for (pid, c) in changes {
                    writeln!(
                        self.reset_text,
                        "{pid}\t{}\t{}\t{}\t{}\t{}",
                        c.before,
                        c.before - c.gone,
                        c.gone,
                        c.added,
                        c.gone_vram
                    )
                    .unwrap();
                }
            }
        } else {
            self.initial = Some(sample.stats.clone());
            if sample.resets.iter().any(|r| r.time_ns >= sample.start_ns) {
                self.issues
                    .insert("reset in first read, no prior snapshot".into());
            }
        }
        self.samples += 1;
        self.max_read_ns = self.max_read_ns.max(sample.time() - sample.start_ns);
        self.peak = self.peak.max(sample.objects.len());
        if sample.stats.counts["objects"] != sample.objects.len() as u64 {
            self.issues
                .insert("object count changed during a read".into());
        }
        for field in ["dropped", "replaced", "unknown_frees"] {
            if sample.stats.counts[field] > 0 {
                self.issues
                    .insert(format!("nonzero {field} since module load"));
            }
        }
        for (name, hook) in &sample.stats.hooks {
            if hook.status != "yes" {
                self.issues.insert(format!("hook {name} {}", hook.status));
            }
            if hook.missed != 0 {
                self.issues
                    .insert(format!("missed probes for {name} since module load"));
            }
        }
        for (pid, p) in ledger::by_process(&sample.objects) {
            let proc = self.processes.entry(pid).or_default();
            if !proc.name.is_empty() && proc.name != p.comm {
                self.issues
                    .insert(format!("tgid {pid} changed name, possible PID reuse"));
            }
            proc.name = p.comm;
            proc.vram = proc.vram.max(p.vram);
            proc.gtt = proc.gtt.max(p.gtt);
            proc.peak = proc.peak.max(p.counts.values().sum::<u64>() as usize);
        }
        self.previous = Some(sample);
        Ok(())
    }

    fn render(&self) -> Result<String, String> {
        let first = self.initial.as_ref().ok_or("empty capture")?;
        let last = &self.previous.as_ref().ok_or("empty capture")?.stats;
        let ns = last.counts["sampled_ns"] - first.counts["sampled_ns"];
        let seconds = ns as f64 / 1e9;
        let mut out = format!(
            "samples={} elapsed_ms={:.3} max_read_ms={:.3} peak_objects={} reset_records={}\n",
            self.samples,
            seconds * 1e3,
            self.max_read_ns as f64 / 1e6,
            self.peak,
            self.resets
        );
        writeln!(
            out,
            "tgid\tpeak_objects\tpeak_vram_bytes\tpeak_gtt_bytes\tcreated\tgone\tprocess"
        )
        .unwrap();
        for (pid, p) in &self.processes {
            writeln!(
                out,
                "{pid}\t{}\t{}\t{}\t{}\t{}\t{}",
                p.peak, p.vram, p.gtt, p.created, p.gone, p.name
            )
            .unwrap();
        }
        writeln!(
            out,
            "last_seen_age_ms\t<10\t10..99\t100..999\t1000..9999\t>=10000"
        )
        .unwrap();
        writeln!(
            out,
            "gone_objects\t{}\t{}\t{}\t{}\t{}",
            self.ages[0], self.ages[1], self.ages[2], self.ages[3], self.ages[4]
        )
        .unwrap();
        writeln!(out, "hook\thits\thits_per_s\tmissed").unwrap();
        for (name, hook) in &last.hooks {
            let old = &first.hooks[name];
            let missed = hook.missed - old.missed;
            if let (Some(start), Some(end)) = (old.hits, hook.hits) {
                let delta = end - start;
                if delta != 0 || missed != 0 {
                    writeln!(
                        out,
                        "{name}\t{delta}\t{:.2}\t{missed}",
                        delta as f64 / seconds
                    )
                    .unwrap();
                }
            } else if missed > 0 {
                writeln!(out, "{name}\t-\t-\t{missed}").unwrap();
            }
        }
        for key in [
            "jobs_done",
            "jobs_err",
            "jobs_late",
            "jobs_aborted",
            "dropped",
            "replaced",
            "unknown_frees",
        ] {
            writeln!(out, "{key}={}", last.counts[key] - first.counts[key]).unwrap();
        }
        out.push_str(&self.reset_text);
        for issue in &self.issues {
            writeln!(out, "warning: {issue}").unwrap();
        }
        Ok(out)
    }
}

fn validate_counters(old: &Stats, new: &Stats) -> Result<(), String> {
    if new.hooks.keys().ne(old.hooks.keys()) {
        return Err("hook set changed during capture".into());
    }
    for (key, prev) in &old.hooks {
        let hook = &new.hooks[key];
        if hook.hits.is_some() != prev.hits.is_some()
            || hook.hits < prev.hits
            || hook.missed < prev.missed
        {
            return Err(format!("inconsistent hook counter for {key}"));
        }
    }
    for field in [
        "jobs_done",
        "jobs_err",
        "jobs_late",
        "jobs_aborted",
        "dropped",
        "replaced",
        "unknown_frees",
    ] {
        if new.counts[field] < old.counts[field] {
            return Err(format!("counter decreased: {field}"));
        }
    }
    Ok(())
}

pub fn analyze(reader: impl BufRead) -> Result<String, String> {
    let mut report = Report::default();
    capture::visit(reader, |sample| report.add(sample))?;
    report.render()
}
