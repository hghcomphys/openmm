#!/usr/bin/env python3
"""Benchmark HelloMetal (EAM force) versus system size to check linear scaling.

Usage: benchmark_eam_scaling.py [path/to/HelloMetal] [--steps 5000] [--min-cells 6]
                               [--max-cells 12] [--repeats 3] [--platforms CUDA CPU Reference]
                               [--plot scaling.png]

Each size is run with N steps and with 0 steps; the difference removes start-up
costs (plugin loading, CUDA initialisation), leaving the time spent in the MD loop.
The shortest of the repeats is reported.
The platform is forced through OPENMM_DEFAULT_PLATFORM; platforms that are not
available are skipped.  The plot is saved with matplotlib
(run with "pixi run python" if it is not in your default Python).
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile
import time


def run(binary, cells, steps, workdir, platform):
    start = time.perf_counter()
    out = subprocess.run([binary, "Cu", str(cells), "300", str(steps), "-1"],
                         cwd=workdir, capture_output=True, text=True, check=True,
                         env={**os.environ, "OPENMM_DEFAULT_PLATFORM": platform}).stdout
    elapsed = time.perf_counter() - start
    m = re.search(r"Using OpenMM platform (\w+), (\d+)", out)
    return elapsed, m.group(1), int(m.group(2))


def fit_line(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    a = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    b = my - a * mx
    ss_res = sum((y - (a * x + b)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - my) ** 2 for y in ys)
    return a, b, 1 - ss_res / ss_tot


def save_plot(path, results, steps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4.5), squeeze=False)
    for ax, (platform, (atoms, times, (a, b, r2))) in zip(axes[0], results.items()):
        xs = [0, max(atoms) * 1.05]
        ax.plot(atoms, times, "o-", label="measured")
        ax.plot(xs, [a * x + b for x in xs], "--", color="crimson", label=f"linear fit (R$^2$ = {r2:.4f})")
        ax.set_xlabel("number of atoms")
        ax.set_ylabel("time (s)")
        ax.set_title(f"{platform}")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle(f"HelloMetal (Cu, EAM): time for {steps} steps")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def benchmark(binary, platform, args):
    atoms, times = [], []
    print(f"\n== {platform} ==")
    print(f"{'cells':>5} {'atoms':>8} {'platform':>9} {'time/s':>9} {'ms/step':>9} {'us/step/atom':>13}")
    with tempfile.TemporaryDirectory() as workdir:  # HelloMetal writes Cu.xyz to its cwd
        for cells in range(args.min_cells, args.max_cells + 1):
            best = None
            for _ in range(args.repeats):
                t_run, used, n = run(binary, cells, args.steps, workdir, platform)
                t_base, _, _ = run(binary, cells, 0, workdir, platform)
                t = t_run - t_base
                best = t if best is None else min(best, t)
            if used != platform:
                raise RuntimeError(f"Expected the {platform} platform but OpenMM chose {used}")
            atoms.append(n)
            times.append(best)
            print(f"{cells:>5} {n:>8} {used:>9} {best:>9.3f} {1e3*best/args.steps:>9.3f} {1e6*best/args.steps/n:>13.4f}")
    fit = fit_line(atoms, times)
    print(f"Linear fit: time = {fit[0]:.3e} s/atom * atoms + {fit[1]:.3f} s,  R^2 = {fit[2]:.4f}")
    return atoms, times, fit


def main():
    p = argparse.ArgumentParser()
    p.add_argument("binary", nargs="?", default="./HelloMetal")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--min-cells", type=int, default=6)
    p.add_argument("--max-cells", type=int, default=12)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--platforms", nargs="+", default=["CUDA"])
    p.add_argument("--plot", default="hellometal_scaling.png", help="output image file")
    args = p.parse_args()
    binary = os.path.abspath(args.binary)

    # Relative plugin paths would break because HelloMetal runs in a temporary directory.
    bindir = os.path.dirname(binary)
    os.environ["LD_LIBRARY_PATH"] = bindir + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")
    os.environ.setdefault("OPENMM_PLUGIN_DIR", bindir)

    results = {}
    for platform in args.platforms:
        try:
            results[platform] = benchmark(binary, platform, args)
        except (RuntimeError, subprocess.CalledProcessError) as e:
            print(f"Skipping {platform}: {e}")
    if not results:
        sys.exit("No platform could be benchmarked")

    save_plot(args.plot, results, args.steps)
    print(f"\nPlot saved to {args.plot}")


if __name__ == "__main__":
    main()
