"""Tests pli/examples/tilted_views.py on files of simulated tissue, in the right and in the wrong order. After `pip install ".[examples]"`:

    python3 pli/tests/example.py
"""
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np

here = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(here / "python"), str(here / "comparisons")]
import bismuth_pli as pli  # noqa: E402
from compare import angle, axis  # noqa: E402
from slant import simulated  # noqa: E402

images, truth, sure = simulated(256, seed=1)
images = images.astype(np.uint16)
with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    for i, view in enumerate(images):
        np.save(folder / f"{i}.npy", view)
        np.save(folder / f"mirrored{i}.npy", view[:, ::-1])
        with h5py.File(folder / f"{i}.h5", "w") as file:  # with the filter angles last
            file["Image"] = np.moveaxis(view, 0, 2)

    def run(case):
        name, views, *options = case
        done = subprocess.run([sys.executable, here / "examples/tilted_views.py", *views, *options, "-o", folder / name], cwd=folder, capture_output=True, text=True)
        return name, done.returncode, done.stdout + done.stderr

    cases = [("demonstration", []), ("npy", [f"{i}.npy" for i in range(5)]), ("h5", [f"{i}.h5" for i in range(5)]),
             ("mirrored", [f"mirrored{i}.npy" for i in range(5)], "--down"), ("undeclared", [f"mirrored{i}.npy" for i in range(5)]),
             ("turned", [f"{i}.npy" for i in (0, 2, 3, 4, 1)]), ("swapped", [f"{i}.npy" for i in (0, 1, 4, 3, 2)]),
             ("four", [f"{i}.npy" for i in range(4)]), ("mixed", ["0.h5"] + [f"{i}.npy" for i in range(1, 5)])]
    with ThreadPoolExecutor(3) as pool:
        for name, code, said in pool.map(run, cases):
            assert (code != 0) == (name in ("four", "mixed")) and "Traceback" not in said, said
            hint = {"undeclared": "with --down", "turned": "towards 90, 180, 270, 0", "swapped": "towards 0, 270, 180, 90"}.get(name)
            assert ("WARNING" in said) == (hint is not None) and (hint or "") in said, (name, said)
            if name in ("npy", "h5", "mirrored"):
                direction, inclination = (np.radians(pli.read(folder / name / f"{kind}.h5")[0]) for kind in ("direction", "inclination"))
                step = -1 if name == "mirrored" else 1
                off = np.nanmean(angle(axis(direction[::step], inclination[::step]), truth)[sure])
                assert off < 4, (name, off)
            if code == 0:
                assert (folder / name / "fibres.png").stat().st_size > 10000
print("pli_example: all passed")
