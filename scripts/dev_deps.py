"""
Wheels of the dev versions of the dependencies from TestPyPI for checking the wheels of the package

Description:
    A dependency in a dev version, before the release of its supplier, is only on TestPyPI. Its
    wheel for the current interpreter, without dependencies, goes into a directory for
    --find-links; the other dependencies are installed from PyPI. Without dev versions in
    pyproject.toml the directory stays empty

Usage:
    python scripts/dev_deps.py DIRECTORY
"""

import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    dest = Path(sys.argv[1])
    dest.mkdir(parents=True, exist_ok=True)
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    for spec in project["dependencies"]:
        if re.search(r"\.dev\d", spec):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "download",
                    "--quiet",
                    "--no-deps",
                    "--only-binary",
                    ":all:",
                    "--dest",
                    str(dest),
                    "--index-url",
                    "https://test.pypi.org/simple/",
                    spec,
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
