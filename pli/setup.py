"""Called by pip: builds the Rust library and puts it beside the Python module."""
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py

here = Path(__file__).resolve().parent
library = {"win32": "bismuth_pli.dll", "darwin": "libbismuth_pli.dylib"}.get(sys.platform, "libbismuth_pli.so")


class Build(build_py):
    def run(self):
        super().run()
        if not (here.parent / "core/Cargo.toml").exists():
            raise SystemExit("bismuth-pli is built inside its repository: clone https://github.com/oussama-lassiri/bismuth")
        if not shutil.which("cargo"):
            raise SystemExit("bismuth-pli needs Rust: install it from https://rustup.rs, open a new terminal and try again")
        if subprocess.run(["cargo", "build", "--release", "--locked", "--target-dir", "target"], cwd=here).returncode:
            raise SystemExit("cargo could not build bismuth-pli, for the reason above. It needs Rust 1.88 or newer: try `rustup update`")
        if not self.editable_mode:  # An editable install finds the library in target.
            shutil.copy2(here / "target/release" / library, self.build_lib)


class Wheel(bdist_wheel):
    """For one system, but for every version of Python."""
    def finalize_options(self):
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self):
        return "py3", "none", super().get_tag()[2]


setup(cmdclass={"build_py": Build, "bdist_wheel": Wheel})
