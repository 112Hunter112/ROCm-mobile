//! Parser for the tab-separated `objects` file of the nooks_ledger module.

use std::collections::{BTreeMap, BTreeSet};

/// Columns the module prints. A mismatch means module and tool are out of step.
pub const HEADER: &str = "kind\ttgid\tkey\ta\tb\tc\td\tage_ms\towner\tring\tcomm";
const WITH_GENERATION: &str = "kind\ttgid\tkey\ta\tb\tc\td\tage_ms\towner\tring\tcomm\tgeneration";

const DOMAIN_GTT: u64 = 0x2; // AMDGPU_GEM_DOMAIN_GTT
const DOMAIN_VRAM: u64 = 0x4; // AMDGPU_GEM_DOMAIN_VRAM
const KFD_VRAM: u64 = 0x1; // KFD_IOC_ALLOC_MEM_FLAGS_VRAM
const KFD_GTT: u64 = 0x2; // KFD_IOC_ALLOC_MEM_FLAGS_GTT
const KFD_AQL_QUEUE_MEM: u64 = 1 << 27; // KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Object {
    pub kind: String,
    pub tgid: u32,
    pub key: u64,
    pub a: u64,
    pub b: u64,
    pub c: u64,
    pub d: u64,
    pub age_ms: u64,
    pub owner: String,
    pub ring: String,
    pub comm: String,
    pub generation: Option<u64>,
}

/// What makes an object the same one across two snapshots.
pub type Id = (String, String, u32, u64);

impl Object {
    pub fn id(&self) -> Id {
        (self.kind.clone(), self.owner.clone(), self.tgid, self.key)
    }

    /// KFD allocates half of what it is asked for AQL queue rings.
    fn kfd_bytes(&self) -> u64 {
        if self.b & KFD_AQL_QUEUE_MEM != 0 {
            (self.a / 2).next_multiple_of(4096)
        } else {
            self.a
        }
    }

    pub fn vram(&self) -> u64 {
        match self.kind.as_str() {
            "buf_drm" if self.b & DOMAIN_VRAM != 0 => self.a,
            "buf_kfd" if self.b & KFD_VRAM != 0 => self.kfd_bytes(),
            _ => 0,
        }
    }

    pub fn gtt(&self) -> u64 {
        match self.kind.as_str() {
            "buf_drm" if self.b & DOMAIN_VRAM == 0 && self.b & DOMAIN_GTT != 0 => self.a,
            "buf_kfd" if self.b & KFD_VRAM == 0 && self.b & KFD_GTT != 0 => self.kfd_bytes(),
            _ => 0,
        }
    }
}

fn hex(s: &str) -> Result<u64, String> {
    let digits = s
        .strip_prefix("0x")
        .ok_or_else(|| format!("expected hex, got {s:?}"))?;
    u64::from_str_radix(digits, 16).map_err(|e| format!("{s:?}: {e}"))
}

fn dec<T: std::str::FromStr>(s: &str) -> Result<T, String> {
    s.parse()
        .map_err(|_| format!("expected a number, got {s:?}"))
}

fn parse_line(line: &str, columns: usize) -> Result<Object, String> {
    let f: Vec<&str> = line.split('\t').collect();
    if f.len() != columns {
        return Err(format!("expected {columns} fields, got {}", f.len()));
    }
    let generation = f.get(11).map(|v| dec(v)).transpose()?;
    if generation == Some(0) {
        return Err("zero object generation".into());
    }
    if f[0].is_empty() || f[8].is_empty() || line.chars().any(|c| c.is_control() && c != '\t') {
        return Err("invalid object kind, owner or control character".into());
    }
    Ok(Object {
        kind: f[0].into(),
        tgid: dec(f[1])?,
        key: hex(f[2])?,
        a: hex(f[3])?,
        b: hex(f[4])?,
        c: hex(f[5])?,
        d: hex(f[6])?,
        age_ms: dec(f[7])?,
        owner: f[8].into(),
        ring: f[9].into(),
        comm: f[10].into(),
        generation,
    })
}

pub fn parse(text: &str) -> Result<Vec<Object>, String> {
    let mut lines = text.lines();
    let columns = match lines.next() {
        Some(HEADER) => 11,
        Some(WITH_GENERATION) => 12,
        _ => return Err("not an objects file: unexpected header".into()),
    };
    let mut objects = Vec::new();
    let mut seen = BTreeSet::new();
    let mut bytes = 0_u64;
    for (i, line) in lines.enumerate() {
        let number = i + 2;
        let object = parse_line(line, columns).map_err(|e| format!("line {number}: {e}"))?;
        if !seen.insert(object.id()) {
            return Err(format!("line {number}: duplicate object key"));
        }
        bytes = bytes
            .checked_add(object.vram())
            .and_then(|n| n.checked_add(object.gtt()))
            .ok_or_else(|| format!("line {number}: memory total exceeds u64"))?;
        objects.push(object);
    }
    Ok(objects)
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Process {
    pub comm: String,
    pub vram: u64,
    pub gtt: u64,
    pub kfd_vram: u64,
    pub drm_vram: u64,
    pub counts: BTreeMap<String, u64>,
}

pub fn by_process(objects: &[Object]) -> BTreeMap<u32, Process> {
    let mut out: BTreeMap<u32, Process> = BTreeMap::new();
    for o in objects {
        let p = out.entry(o.tgid).or_default();
        p.comm.clone_from(&o.comm);
        p.vram += o.vram();
        p.gtt += o.gtt();
        if o.kind == "buf_kfd" {
            p.kfd_vram += o.vram();
        } else {
            p.drm_vram += o.vram();
        }
        *p.counts.entry(o.kind.clone()).or_default() += 1;
    }
    out
}

/// Objects only in `new`, and objects only in `old`.
///
/// A generation change identifies reuse even within the same millisecond.
/// Legacy snapshots have only age, which can miss a fast recycle.
pub fn diff<'a>(old: &'a [Object], new: &'a [Object]) -> (Vec<&'a Object>, Vec<&'a Object>) {
    let before: BTreeMap<Id, &Object> = old.iter().map(|o| (o.id(), o)).collect();
    let after: BTreeMap<Id, &Object> = new.iter().map(|o| (o.id(), o)).collect();
    let same = |x: &Object, y: &Object| match (x.generation, y.generation) {
        (Some(a), Some(b)) => a == b,
        _ => y.age_ms >= x.age_ms,
    };

    let added = after
        .iter()
        .filter(|(id, n)| !before.get(id).is_some_and(|o| same(o, n)))
        .map(|(_, o)| *o)
        .collect();
    let gone = before
        .iter()
        .filter(|(id, o)| !after.get(id).is_some_and(|n| same(o, n)))
        .map(|(_, o)| *o)
        .collect();
    (added, gone)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(kind: &str, tgid: u32, key: u64, a: u64, b: u64, age: u64) -> String {
        format!("{kind}\t{tgid}\t{key:#x}\t{a:#x}\t{b:#x}\t0x0\t0x0\t{age}\tf00d\t-\tmy app")
    }

    fn file(rows: &[String]) -> Vec<Object> {
        parse(&format!("{HEADER}\n{}\n", rows.join("\n"))).unwrap()
    }

    #[test]
    fn sums_memory_by_domain_and_path() {
        let o = file(&[
            row("buf_drm", 7, 1, 100, 0x6, 5), // VRAM|GTT counts as VRAM only
            row("buf_drm", 7, 2, 10, 0x2, 5),
            row("buf_kfd", 7, 1, 1000, 0x1, 5),
            row("map", 7, 0x1000, 9999, 1, 5), // mappings are not memory
        ]);
        let p = &by_process(&o)[&7];
        assert_eq!(
            (p.vram, p.gtt, p.drm_vram, p.kfd_vram),
            (1100, 10, 100, 1000)
        );
        assert_eq!(p.counts["buf_drm"], 2);
        assert_eq!(p.comm, "my app");
    }

    #[test]
    fn diff_sees_new_gone_and_recycled_handles() {
        let old = file(&[
            row("ctx", 1, 1, 0, 0, 100),
            row("ctx", 1, 2, 0, 0, 100),
            row("ctx", 1, 3, 0, 0, 100),
        ]);
        let new = file(&[
            row("ctx", 1, 1, 0, 0, 900),
            row("ctx", 1, 2, 0, 0, 10),
            row("ctx", 1, 4, 0, 0, 10),
        ]);
        let (added, gone) = diff(&old, &new);
        let keys = |v: Vec<&Object>| v.iter().map(|o| o.key).collect::<Vec<_>>();
        assert_eq!(keys(added), [2, 4]);
        assert_eq!(keys(gone), [2, 3]);
    }

    #[test]
    fn generation_identifies_reuse_even_when_age_increases() {
        let snap = |generation, age| {
            let object = row("buf_drm", 7, 3, 4096, 4, age);
            parse(&format!("{WITH_GENERATION}\n{object}\t{generation}\n")).unwrap()
        };
        let first = snap(2, 4);
        let retained = snap(2, 9);
        let replaced = snap(3, 9);
        assert_eq!(diff(&first, &retained), (vec![], vec![]));
        let (added, gone) = diff(&first, &replaced);
        assert_eq!(added[0].generation, Some(3));
        assert_eq!(gone[0].generation, Some(2));
    }

    #[test]
    fn rejects_inconsistent_snapshots() {
        let a = row("buf_drm", 1, 1, u64::MAX, 4, 0);
        let b = row("buf_drm", 1, 2, 1, 4, 0);
        for bad in [
            format!("{HEADER}\n{a}\n{a}"),
            format!("{HEADER}\n{a}\n{b}"),
            format!("{WITH_GENERATION}\n{a}"),
            format!("{WITH_GENERATION}\n{a}\t0"),
            format!("{HEADER}\n{a}\x1b"),
        ] {
            assert!(parse(&bad).is_err());
        }
    }

    #[test]
    fn aql_rings_count_half() {
        let o = file(&[row(
            "buf_kfd",
            7,
            1,
            0x4000,
            KFD_AQL_QUEUE_MEM | KFD_VRAM,
            5,
        )]);
        assert_eq!(o[0].vram(), 0x2000);
    }

    #[test]
    fn rejects_bad_input() {
        assert!(parse("").is_err());
        assert!(parse("kind\ttgid\n").is_err());
        let e = parse(&format!(
            "{HEADER}\nctx\t1\tzz\t0x0\t0x0\t0x0\t0x0\t1\tf\t-\tx\n"
        ));
        assert!(e.unwrap_err().starts_with("line 2:"));
        assert!(parse(&format!("{HEADER}\nctx\t1\n")).is_err());
        assert_eq!(parse(&format!("{HEADER}\n")).unwrap(), []);
    }
}
