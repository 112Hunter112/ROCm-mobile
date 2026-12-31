"""Offline checks for the Nooks-GPU repository. No device or root access."""
import argparse
import ast
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
OPT = ROOT / "opt"
CONTROL = ROOT / "nooks-gpu" / "nooksctl"
GUEST = ROOT / "nooks-gpu" / "ledger" / "test"
PYTHON = (sys.executable, "-B")
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
           TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="-1",
           HIP_VISIBLE_DEVICES="-1", JAX_PLATFORMS="cpu", CARGO_NET_OFFLINE="true")


def run(*args, cwd=ROOT):
    print("+", *args, flush=True)
    subprocess.run(args, cwd=cwd, env=ENV, check=True)


def data():
    for folder in (OPT, OPT / "jax_optim", ROOT / "scripts"):
        for path in folder.glob("*.py"):
            ast.parse(path.read_bytes(), filename=str(path.relative_to(ROOT)))
    run(*PYTHON, "-m", "unittest", "discover", "-v", "-s", "scripts")
    run(*PYTHON, "-m", "unittest", "-v", "test_results", cwd=OPT)
    run(*PYTHON, "scripts/verify_vm.py")
    run(*PYTHON, "overhead.py", "--report", "--paired", "--log",
        "results/overhead_ab.jsonl", cwd=OPT)


def rust():
    run("cargo", "fmt", "--", "--check", cwd=CONTROL)
    run("cargo", "test", "--locked", "--offline", cwd=CONTROL)
    run("cargo", "clippy", "--locked", "--offline", "--all-targets",
        "--", "-D", "warnings", cwd=CONTROL)
    run("cargo", "build", "--locked", "--offline", "--release", cwd=CONTROL)
    for args in (("summary", "examples/before.tsv"),
                 ("diff", "examples/before.tsv", "examples/after.tsv"),
                 ("report", "examples/mock-reset.nooks")):
        run("cargo", "run", "--quiet", "--offline", "--locked", "--release",
            "--", *args, cwd=CONTROL)


def linux():
    for script in (GUEST / "run-vm.sh", OPT / "run_overhead_ab.sh"):
        run("bash", "-n", script)
    for client in ("test_ledger.c", "test_kfd.c", "recovery.c"):
        run("gcc", "-O2", "-Wall", "-Werror", "-pthread", "-fsyntax-only", client, cwd=GUEST)


def models():
    run(*PYTHON, "-m", "unittest", "-v", "test_models", cwd=OPT)
    run(*PYTHON, "-c", "import bench, gemm, hipk, prof, whichkernel", cwd=OPT)


def jax():
    run(*PYTHON, "-m", "pytest", "-q", "-p", "no:cacheprovider", cwd=OPT / "jax_optim")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    optional = {
        "rust": (rust, "Test, lint, build and run the Rust reader"),
        "linux": (linux, "Check shell and Linux userspace C sources"),
        "models": (models, "Run CPU PyTorch and Transformers tests"),
        "jax": (jax, "Run the optimizer tests on the CPU backend"),
    }
    for name, (_, label) in optional.items():
        parser.add_argument("--" + name, action="store_true", help=label)
    args = parser.parse_args()
    completed = ["data"]
    skipped = []
    try:
        data()
        for name, (check, _) in optional.items():
            if getattr(args, name):
                check()
                completed.append(name)
            else:
                skipped.append(name)
    except (OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Check failed ({exc})\n")
    print("Passed", ", ".join(completed))
    if skipped:
        print("Optional checks skipped", ", ".join(skipped))
    print("Live VM and hardware runs are separate from this offline check.")


if __name__ == "__main__":
    main()
