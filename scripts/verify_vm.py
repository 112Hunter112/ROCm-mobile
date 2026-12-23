"""Validate Nooks guest transcripts and summarize cooperative replay timings."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
from statistics import median, quantiles


RESULTS = Path(__file__).resolve().parents[1] / "docs" / "results"
GUESTS = [RESULTS / f"vm-{v}.txt" for v in ("6.8.0-147", "7.0.0-43")]
HEADER = "trial\tmode\tbytes\tcheckpoint_ns\tbuild_ns\tready_ns\tverified_bytes"
OUTCOMES = {
    "normal": "done", "io_error": "error", "cancel": "error",
    "abort": "aborted", "late": "late", "hold_reset_release": "done",
}
MODES = {"restore": 16, "empty": 2, "corrupt": 2, "alloc_fail": 2}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def section(text, start, end):
    require(text.count(start) == 1 and text.count(end) == 1,
            f"missing or duplicate marker for {start}")
    body, found, _ = text.split(start, 1)[1].partition(end)
    require(found, f"out-of-order section {start}")
    return body.strip("\n")


def recovery(body):
    header, *lines = body.splitlines()
    require(header == HEADER, "unexpected recovery columns")
    counts = Counter()
    timings = defaultdict(list)
    for expected, line in enumerate(lines, 1):
        trial, mode, size, copy, build, ready, verified = line.split("\t")
        size, copy, build, ready, verified = map(int, (size, copy, build, ready, verified))
        require(int(trial) == expected, "repeated or missing trial")
        require(copy > 0 and build > 0, f"invalid timing in trial {trial}")
        counts[size, mode] += 1
        if mode == "restore":
            require(ready >= build and verified == size, f"incomplete restoration in trial {trial}")
            timings[size].append((copy, build, ready))
        else:
            require(ready == verified == 0, f"unsafe resume in trial {trial}")
    expected_counts = {(size, mode): n for size in (65536, 1048576) for mode, n in MODES.items()}
    require(counts == expected_counts, "incorrect number of trials by size and mode")
    return timings


def validate(text):
    require(not re.search(r"FAIL|BUG:|WARNING: CPU:|Oops:|Kernel panic|Call Trace:|soft lockup|"
                          r"general protection fault|RESULT: guest failed", text), "guest failure")
    for marker in ("RESULT: all checks passed", "fault reset window: 32/32 markers verified",
                   "== reload under load: ok", "== end"):
        require(text.splitlines().count(marker) == 1, f"missing or duplicate {marker}")
    require(re.findall(r"^reload (\d+): ok$", text, re.M) == list("12345"), "incomplete reloads")
    require(re.search(r"^traffic: [1-9]\d* create/close pairs$", text, re.M), "no reload traffic")
    faults = section(text, "== controlled scheduler faults", "== recovery begin")
    cases = re.findall(r"^fault case=(\w+) outcome=(\w+) verified=(\d+)$", faults, re.M)
    require(sorted(cases) == sorted((k, v, "40") for k, v in OUTCOMES.items()),
            "fault cases do not match the six expected outcomes")
    # Count only the three quiescent mock checkpoints. Recorded live samples
    # in the optional Rust section legitimately have nonzero object counts.
    mock = section(text, "== mock", "== controlled scheduler faults")
    end = section(text, "== recovery end", "reload 1: ok")
    for i, block in enumerate((mock, faults, end)):
        stats = block.split("== capture begin")[0]
        require(re.findall(r"^objects=.*$", stats, re.M) ==
                ["objects=0 dropped=0 replaced=0 unknown_frees=0"], "incomplete object accounting")
        hooks = re.findall(r"^(\w+)\s+yes\s+(\d+|-)\s+(\d+)$", stats, re.M)
        require(hooks and all(int(n) == 0 for _, _, n in hooks), "missing stats or missed probes")
        armed = [int(n) for name, n, _ in hooks if name == "drm_sched_job_arm"]
        require(armed == [35345 if i else 35105], "unexpected number of armed jobs")
        match = re.search(r"^jobs_done=(\d+) jobs_err=(\d+) jobs_late=(\d+) jobs_aborted=(\d+)$",
                          stats, re.M)
        require(match, "missing job outcomes")
        done, errors, late, aborted = map(int, match.groups())
        require(done + errors + late + aborted == armed[0], "unaccounted job")
        require((errors, aborted) == ((82, 41) if i else (2, 1)), "wrong error or abort count")
        require(late >= (41 if i else 1), "missing late completion")
    return recovery(section(text, "== recovery begin", "== recovery end"))


def report(path):
    timings = validate(path.read_text(encoding="utf-8"))
    print(f"{path.name}   240 jobs checked   32 verified restores   12 rejected controls")
    print("bytes    n   copy ms   build ms   ready ms   ready Q1..Q3 ms")
    for size, trials in sorted(timings.items()):
        copy, build, ready = zip(*trials)
        q1, mid, q3 = quantiles(ready, method="inclusive")
        print(f"{size:7} {len(trials):2} {median(copy)/1e6:9.3f} {median(build)/1e6:10.3f}"
              f" {mid/1e6:10.3f}   {q1/1e6:.3f}..{q3/1e6:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="*", default=GUESTS)
    for log in parser.parse_args().logs:
        try:
            report(log)
        except (OSError, ValueError) as error:
            parser.error(f"{log.name} failed validation ({error})")
