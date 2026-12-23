//! Streaming, private captures. The recorder never changes driver state.
use crate::ledger::{self, Object};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::time::Duration;

const FORMAT: &str = "nooks-ledger-v1";
const COUNTERS: &[&str] = &[
    "objects",
    "dropped",
    "replaced",
    "unknown_frees",
    "jobs_done",
    "jobs_err",
    "jobs_late",
    "jobs_aborted",
    "instance_ns",
    "sampled_ns",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hook {
    pub status: String,
    pub hits: Option<u64>,
    pub missed: u64,
}

#[derive(Debug, Clone)]
pub struct Stats {
    pub hooks: BTreeMap<String, Hook>,
    pub counts: BTreeMap<String, u64>,
}

fn number(s: &str) -> Result<u64, String> {
    s.parse()
        .map_err(|_| format!("expected an unsigned integer, got {s:?}"))
}

impl Stats {
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut lines = text.lines();
        let header: Vec<_> = lines
            .next()
            .unwrap_or_default()
            .split_whitespace()
            .collect();
        if header != ["hook", "registered", "hits", "nmissed"] {
            return Err("unexpected ledger stats header".into());
        }
        let mut hooks = BTreeMap::new();
        let mut counts = BTreeMap::new();
        for line in lines {
            if line.contains('=') {
                for field in line.split_whitespace() {
                    let (k, v) = field.split_once('=').ok_or("invalid counter")?;
                    if counts.insert(k.to_owned(), number(v)?).is_some() {
                        return Err(format!("duplicate counter {k:?}"));
                    }
                }
            } else {
                let f: Vec<_> = line.split_whitespace().collect();
                if f.len() != 4
                    || !matches!(f[1], "yes" | "NO" | "GONE")
                    || !f[0].bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                {
                    return Err(format!("invalid hook row {line:?}"));
                }
                let hook = Hook {
                    status: f[1].into(),
                    hits: if f[2] == "-" {
                        None
                    } else {
                        Some(number(f[2])?)
                    },
                    missed: number(f[3])?,
                };
                if hooks.insert(f[0].to_owned(), hook).is_some() {
                    return Err(format!("duplicate hook {:?}", f[0]));
                }
            }
        }
        if hooks.is_empty() {
            return Err("no hooks listed".into());
        }
        for &field in COUNTERS {
            if !counts.contains_key(field) {
                return Err(format!("missing {field} in stats, check ledger version"));
            }
        }
        Ok(Self { hooks, counts })
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct Reset {
    pub seq: u64,
    pub time_ns: u64,
    pub source: String,
    pub tgid: u32,
    pub live: u64,
}

fn resets(text: &str) -> Result<Vec<Reset>, String> {
    let mut lines = text.lines();
    let header =
        "seq\tt_ns\tsource\ttgid\tbuf_drm\tuserptr\timport\tbuf_kfd\tmap\tctx\tqueue\tjob\tcomm";
    if lines.next() != Some(header) {
        return Err("unexpected resets header".into());
    }
    let mut result: Vec<Reset> = Vec::new();
    for line in lines {
        let f: Vec<_> = line.split('\t').collect();
        if f.len() != 13 || !matches!(f[2], "device" | "done") {
            return Err(format!("invalid reset row {line:?}"));
        }
        let mut live = 0_u64;
        for n in &f[4..12] {
            live = live
                .checked_add(number(n)?)
                .ok_or("reset live count overflow")?;
        }
        let event = Reset {
            seq: number(f[0])?,
            time_ns: number(f[1])?,
            source: f[2].to_owned(),
            tgid: f[3].parse().map_err(|_| "invalid reset reporter")?,
            live,
        };
        if let Some(prev) = result.last() {
            if prev.seq.checked_add(1) != Some(event.seq) || event.time_ns < prev.time_ns {
                return Err("unordered reset log".into());
            }
        }
        result.push(event);
    }
    Ok(result)
}

#[derive(Debug)]
pub struct Sample {
    pub start_ns: u64,
    pub stats: Stats,
    pub objects: Vec<Object>,
    pub resets: Vec<Reset>,
}

impl Sample {
    pub fn time(&self) -> u64 {
        self.stats.counts["sampled_ns"]
    }

    fn parse(start_ns: u64, objects: &str, events: &str, stats: &str) -> Result<Self, String> {
        let stats = Stats::parse(stats)?;
        let resets = resets(events)?;
        let objects = ledger::parse(objects)?;
        let end = stats.counts["sampled_ns"];
        let instance = stats.counts["instance_ns"];
        if start_ns < instance
            || start_ns > end
            || resets
                .iter()
                .any(|r| r.time_ns < instance || r.time_ns > end)
        {
            return Err("timestamps outside the module lifetime".into());
        }
        if objects.iter().any(|obj| obj.generation.is_none()) {
            return Err("recording needs the ledger with object generations".into());
        }
        Ok(Self {
            start_ns,
            stats,
            objects,
            resets,
        })
    }

    pub fn follows(&self, prev: &Self) -> Result<(), String> {
        if self.stats.counts["instance_ns"] != prev.stats.counts["instance_ns"] {
            return Err("ledger reloaded during capture".into());
        }
        if self.start_ns < prev.time() || self.time() <= prev.time() {
            return Err("samples out of order".into());
        }
        Ok(())
    }
}

fn bounds(count: u64, gap: u64) -> Result<(), String> {
    if !(2..=100_000).contains(&count) || !(1..=60_000).contains(&gap) {
        return Err("expected 2..100000 samples and a gap of 1..60000 ms".into());
    }
    Ok(())
}

fn read(root: &Path, name: &str) -> Result<String, String> {
    let p = root.join(name);
    let text = fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    if !text.ends_with('\n') || text.lines().any(|s| s.starts_with('@')) {
        return Err(format!("invalid or partial {name} table"));
    }
    Ok(text)
}

/// Collect all three tables inside a pair of monotonic stats reads. These
/// bounds make resets during a non-atomic sample visible to the analyst.
pub fn record(root: &Path, output: &Path, count: &str, gap_ms: &str) -> Result<(), String> {
    let (count, gap) = (number(count)?, number(gap_ms)?);
    bounds(count, gap)?;
    let initial = Stats::parse(&read(root, "stats")?)?;
    let mut options = OpenOptions::new();
    options.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut out = options
        .open(output)
        .map_err(|e| format!("{}: {e}", output.display()))?;
    writeln!(out, "{FORMAT}\t{count}\t{gap}").map_err(|e| e.to_string())?;
    let mut last = initial.counts["sampled_ns"];
    for i in 0..count {
        if i != 0 {
            std::thread::sleep(Duration::from_millis(gap));
        }
        let before = Stats::parse(&read(root, "stats")?)?;
        let start = before.counts["sampled_ns"];
        let objects = read(root, "objects")?;
        let events = read(root, "resets")?;
        let counters = read(root, "stats")?;
        let sample = Sample::parse(start, &objects, &events, &counters)?;
        if [&before, &sample.stats]
            .iter()
            .any(|s| s.counts["instance_ns"] != initial.counts["instance_ns"])
        {
            return Err("ledger reloaded while recording".into());
        }
        if start < last || (i > 0 && sample.time() <= last) {
            return Err("ledger clock did not advance".into());
        }
        last = sample.time();
        write!(
            out,
            "@sample\t{start}\n{objects}@resets\n{events}@stats\n{counters}@end\n"
        )
        .map_err(|e| e.to_string())?;
        println!(
            "sample {}/{} objects={}",
            i + 1,
            count,
            sample.objects.len()
        );
    }
    out.sync_all().map_err(|e| e.to_string())
}

fn line(reader: &mut impl BufRead) -> Result<String, String> {
    let mut buf = String::new();
    reader.read_line(&mut buf).map_err(|e| e.to_string())?;
    if !buf.ends_with('\n') {
        return Err("truncated capture".into());
    }
    Ok(buf)
}

fn table(reader: &mut impl BufRead, marker: &str) -> Result<String, String> {
    let mut text = String::new();
    loop {
        let s = line(reader)?;
        if s.trim_end() == marker {
            return Ok(text);
        }
        if s.starts_with('@') {
            return Err(format!("expected {marker}"));
        }
        text.push_str(&s);
    }
}

pub fn open(path: &Path) -> Result<BufReader<File>, String> {
    File::open(path)
        .map(BufReader::new)
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// Only one decoded sample needs to be retained by the caller between visits.
pub fn visit(
    mut reader: impl BufRead,
    mut f: impl FnMut(Sample) -> Result<(), String>,
) -> Result<(), String> {
    let header = line(&mut reader)?;
    let fields: Vec<_> = header.trim_end().split('\t').collect();
    if fields.len() != 3 || fields[0] != FORMAT {
        return Err("expected nooks-ledger-v1 capture".into());
    }
    let count = number(fields[1])?;
    bounds(count, number(fields[2])?)?;
    for i in 1..=count {
        let begin = line(&mut reader)?;
        let t = number(
            begin
                .trim_end()
                .strip_prefix("@sample\t")
                .ok_or("expected @sample")?,
        )?;
        let objects = table(&mut reader, "@resets")?;
        let events = table(&mut reader, "@stats")?;
        let counters = table(&mut reader, "@end")?;
        let sample = Sample::parse(t, &objects, &events, &counters)
            .map_err(|e| format!("sample {i}: {e}"))?;
        f(sample)?;
    }
    if !reader.fill_buf().map_err(|e| e.to_string())?.is_empty() {
        return Err("unexpected trailing data".into());
    }
    Ok(())
}
