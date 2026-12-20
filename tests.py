"""Small GPU regression cases. All output files stay in a temporary directory."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import shutil
import subprocess

from PIL import Image, ImageStat

from benchmark import execute, image_error


def compare(task, args, file, dimensions, tolerance, folder):
    images = []
    for mode in ("cpu", "gpu"):
        execute(task, [mode, *args], folder)
        with Image.open(folder / file) as frame:
            if frame.size != dimensions or min(ImageStat.Stat(frame).stddev) < 1:
                raise ValueError(f"{task}: invalid or blank frame")
            images.append(frame.convert("RGB"))
        (folder / file).unlink()
    error = image_error(*images)
    if error > tolerance:
        raise ValueError(f"{task}: mean absolute error {error:.4f} exceeds {tolerance}")
    print(f"{task}: {args}, mean RGB error {error:.4f}/255")


def check(folder):
    for sizes in [(1, 1, 1), (1025, 271, 53), (4096, 512, 64)]:
        execute("super-boring-task", sizes, folder)
    print("Products: single element, partial and complete tiles passed")
    for n in (1, 511, 512, 513, 512*512 + 17):
        execute("reduce-scan", [n], folder)
        execute("filter", [n], folder)
    execute("filter", ["--check"], folder)
    print("Reduction, inclusive scan and filter: boundaries, three levels and signs passed")

    compare("ray-tracing", [153, 101, 3], "out.ppm", (153, 101), 2, folder)
    if shutil.which("ffprobe"):
        frames = subprocess.check_output(
            ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
             "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", "out.ogv"],
            cwd=folder, text=True)
        if int(frames) != 3:
            raise ValueError(f"Expected 3 frames, got {frames}")
    compare("sph", [687, 3], "out.png", (800, 600), 0.1, folder)
    compare("sph", [340, 170], "out.png", (800, 600), 12, folder)
    print("All checks passed")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "6")
    with TemporaryDirectory() as temp:
        check(Path(temp))
