"""Run the five binaries and keep raw timings, CSV tables and example images."""
import csv
import os
from pathlib import Path
from statistics import mean, median
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image, ImageChops, ImageStat

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "build" / "bench"


def execute(name, args, folder):
    binary = ROOT / name / "build" / name
    cmd = [str(binary), *map(str, args)]
    run = subprocess.run(cmd, cwd=folder, text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT)
    if run.returncode:
        raise RuntimeError(f"{' '.join(cmd)}\n{run.stdout}")
    return run.stdout


def image_error(cpu, gpu):
    if cpu.size != gpu.size:
        raise ValueError("Frame dimensions differ")
    return mean(ImageStat.Stat(ImageChops.difference(cpu, gpu)).mean)


def numeric(folder):
    with (RESULTS / "numeric.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["operation", "openmp_us", "opencl_total_us", "copy_in_us",
                         "kernel_us", "copy_out_us"])
        for task in ("super-boring-task", "reduce-scan", "filter"):
            log = execute(task, [], folder)
            (RESULTS / "logs" / f"{task}.txt").write_text(log)
            print(log, flush=True)
            for line in log.splitlines():
                parts = line.split()
                if len(parts) >= 6 and parts[1].endswith("us"):
                    writer.writerow([parts[0], *(s[:-2] for s in parts[1:6])])


def frames(folder, task, sizes, count, example):
    ray = task == "ray-tracing"
    with (RESULTS / f"{task}.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["resolution" if ray else "particles", "frames",
                         "openmp_ms", "opencl_ms", "speedup", "mae_rgb_255"])
        for size in sizes:
            label = "x".join(map(str, size))
            images, times = [], []
            for mode in ("cpu", "gpu"):
                args = [mode, *size, count]
                if ray:
                    args.append("--bench")
                log = execute(task, args, folder)
                (RESULTS / "logs" / f"{task}-{label}-{mode}.txt").write_text(log)
                samples = [line.split() for line in log.splitlines()
                           if line.strip() and line.strip()[0].isdigit()]
                if len(samples) != count:
                    raise ValueError(f"{task}: {len(samples)} measurements, expected {count}")
                # Ray tracing prints microseconds, SPH prints seconds per frame.
                t = median(float(r[2])/1000 if ray else float(r[0])*1000 for r in samples)
                times.append(t)
                file = folder / ("out.ppm" if ray else "out.png")
                with Image.open(file) as frame:
                    images.append(frame.convert("RGB"))
                file.unlink()
                if size == example:
                    images[-1].save(RESULTS / f"{task}-{mode}.png")
            row = [label, count, *[f"{v:.6f}" for v in times],
                   f"{times[0]/times[1]:.3f}", f"{image_error(*images):.6f}"]
            writer.writerow(row)
            out.flush()
            print(task, *row, flush=True)


if __name__ == "__main__":
    (RESULTS / "logs").mkdir(parents=True, exist_ok=True)
    (RESULTS / "logs" / "openmp.txt").write_text("".join(
        f"{key}={os.getenv(key, 'default')}\n"
        for key in ["OMP_NUM_THREADS", "OMP_PROC_BIND", "OMP_PLACES"]))
    with TemporaryDirectory() as temp:
        path = Path(temp)
        numeric(path)
        frames(path, "sph", [(n,) for n in (340, 680, 1360, 2720, 5440)], 240, (1360,))
        frames(path, "ray-tracing", [(3*i, 2*i) for i in (50, 100, 150, 200, 300)],
               60, (600, 400))
    print("Measurements saved to", RESULTS)
