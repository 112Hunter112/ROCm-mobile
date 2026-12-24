use super::analyze;
use crate::capture::{self, Stats};
use std::fs;
use std::path::Path;

const OBJECTS: &str = "kind\ttgid\tkey\ta\tb\tc\td\tage_ms\towner\tring\tcomm\tgeneration\n";
const RESETS: &str =
    "seq\tt_ns\tsource\ttgid\tbuf_drm\tuserptr\timport\tbuf_kfd\tmap\tctx\tqueue\tjob\tcomm\n";

fn counters(time: u64, hits: u64) -> String {
    format!(
        "hook registered hits nmissed\namdgpu_gem_create_ioctl yes {hits} 0\n\
        amdgpu_device_gpu_recover yes - 0\n\
        objects=1 dropped=0 replaced=0 unknown_frees=0\n\
        jobs_done=0 jobs_err=0 jobs_late=0 jobs_aborted=0\n\
        instance_ns=123 sampled_ns={time}\n"
    )
}

fn frame(start: u64, generation: u64, events: &str) -> String {
    let stats = counters(start + 100, generation);
    format!("@sample\t{start}\n{OBJECTS}buf_drm\t8\t0x1\t0x1000\t0x4\t0x0\t0x0\t100\tf00d\t-\tworker\t{generation}\n\
        @resets\n{RESETS}{events}@stats\n{stats}@end\n")
}

fn capture(events: &str) -> String {
    let mut out = "nooks-ledger-v1\t2\t1000\n".to_owned();
    out += &frame(1000, 1, "");
    out += &frame(1_000_001_000, 9, events);
    out
}

const PAIR: &str = "0\t2400\tdevice\t51\t1\t0\t0\t0\t0\t0\t0\t0\tresetter\n\
                    1\t5500\tdone\t51\t1\t0\t0\t0\t0\t0\t0\t0\tresetter\n";

#[test]
fn replays_the_guest_recording_on_other_hosts() {
    let data = include_bytes!("../examples/mock-reset.nooks");
    let s = analyze(&data[..]).unwrap();
    assert!(s.contains("peak_objects=2 reset_records=1"));
    assert!(s.contains("136\t2\t67108864\t16777216\t0\t2\ttest_ledger"));
    assert!(s.contains("reporter=150 live=2 overlaps_read=false"));
    assert!(s.contains("136\t2\t0\t2\t0\t67108864"));
}

#[test]
fn counts_events_but_does_not_double_count_window_changes() {
    let s = analyze(capture(PAIR).as_bytes()).unwrap();
    assert!(s.contains("elapsed_ms=1000.000"));
    assert!(s.contains("reset_records=2"));
    assert!(s.contains("amdgpu_gem_create_ioctl\t8\t8.00\t0"));
    assert!(s.contains("8\t1\t4096\t0\t1\t1\tworker"));
    assert!(s.contains("gone_objects\t0\t0\t1\t0\t0"));
    assert_eq!(s.matches("8\t1\t0\t1\t1\t4096").count(), 1);
    assert!(!s.contains("warning:"));
}

#[test]
fn partial_coverage_and_reset_gaps_are_visible() {
    let data = capture(
        &PAIR
            .replace("0\t2400", "33\t2400")
            .replace("1\t5500", "34\t5500"),
    )
    .replace("yes - 0", "GONE - 2")
    .replace("dropped=0", "dropped=1");
    let s = analyze(data.as_bytes()).unwrap();
    for text in ["ring overflow", "GONE", "missed probes", "nonzero dropped"] {
        assert!(s.contains(text), "{text} absent");
    }
}

#[test]
fn flags_resets_that_overlap_a_table_read() {
    let s = analyze(capture(&PAIR.replace("5500", "1000001050")).as_bytes()).unwrap();
    assert!(s.contains("overlaps_read=true"));
    assert!(s.contains("overlaps_read=false"));
}

#[test]
fn old_events_do_not_count_as_new() {
    let before = "\
0\t600\tdevice\t51\t1\t0\t0\t0\t0\t0\t0\t0\tresetter\n";
    let data = format!(
        "nooks-ledger-v1\t2\t1000\n{}{}",
        frame(1000, 1, before),
        frame(1_000_001_000, 9, before)
    );
    let s = analyze(data.as_bytes()).unwrap();
    assert!(s.contains("reset_records=0"));
    assert!(!s.contains("window "));
}

#[test]
fn rejects_counter_resets_corrupt_tables_and_partial_captures() {
    let data = capture(PAIR);
    for bad in [
        data.replacen("instance_ns=123", "instance_ns=345", 1),
        data.replace("yes 9 0", "yes 0 0"),
        data.replace("yes 9 0", "yes 9 0\namdgpu_gem_create_ioctl yes 1 0"),
        data.replace("sampled_ns=1000001100", "sampled_ns=1100"),
        data.replace("1\t5500", "2\t5500"),
        data.replace("dropped=0", "dropped=unknown"),
        data.replace("jobs_err=0 ", ""),
        data.replace("@resets", "@missing"),
        format!("{data}garbage"),
        data[..data.len() - 1].to_owned(),
    ] {
        assert!(analyze(bad.as_bytes()).is_err(), "accepted {bad}");
    }
    assert!(Stats::parse("unknown").is_err());
}

#[test]
fn recording_does_not_overwrite_an_existing_file() {
    let tmp = std::env::temp_dir().join(format!("nooks-record-{}", std::process::id()));
    fs::create_dir(&tmp).unwrap();
    fs::write(tmp.join("stats"), counters(1000, 2)).unwrap();
    let output = tmp.join("existing");
    fs::write(&output, "preserve me").unwrap();
    assert!(capture::record(&tmp, &output, "2", "20").is_err());
    assert_eq!(fs::read_to_string(&output).unwrap(), "preserve me");
    for (n, gap) in [("0", "1"), ("1", "1"), ("2", "0"), ("3", "60001")] {
        assert!(capture::record(Path::new("."), &output, n, gap)
            .unwrap_err()
            .contains("samples"));
    }
    assert!(capture::record(Path::new("."), &output, "x", "1")
        .unwrap_err()
        .contains("unsigned integer"));
    fs::remove_file(output).unwrap();
    fs::remove_file(tmp.join("stats")).unwrap();
    fs::remove_dir(tmp).unwrap();
}
