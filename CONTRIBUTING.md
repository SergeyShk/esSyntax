# Contributing

Bug reports, ideas and pull requests are welcome, in English or Spanish.

## Reporting a bug or proposing an idea

Open an [issue](https://github.com/SergeyShk/esSyntax/issues/new/choose) using a template. A bug report needs the sentences or the code that reproduce it, the expected and actual result, the output of `essyntax -V` (the versions of esSyntax, anySeg and esMorph) and the versions of Python and the OS. An idea needs the task you are solving and why the current features are not enough.

## Development environment

The project uses [uv](https://docs.astral.sh/uv/) for dependencies, [maturin](https://www.maturin.rs/) to build the Rust module and [ruff](https://docs.astral.sh/ruff/) for linting and formatting. Python 3.11 or newer and [Rust](https://www.rust-lang.org/tools/install) 1.88 or newer are required.

```bash
git clone https://github.com/SergeyShk/esSyntax.git
cd esSyntax

make deps                   # create the environment, install all dependencies and build the Rust module
uv run pre-commit install   # hooks: linters on commit, tests on push
```

The Rust module is built when the package is installed into the environment; `uv run` rebuilds it when the files of `crates/`, `Cargo.toml` or the model `data/es-syntax.bin` (it is embedded in the module) change. The model (`data/es-syntax.bin`) is trained by `make model`: it downloads the UD treebanks and trains the model on MPS or CPU (about an hour on an Apple M3 Pro), with the versions of the training packages pinned in `scripts/train.py.lock`. The full list of commands is in `make help`.

## Checks

Before submitting a pull request, these must pass:

```bash
make lint        # ruff check --fix, ruff format (code and Python in Markdown), mypy, stubtest, cargo fmt, cargo clippy
make test-cov    # pytest with docstring examples (doctest) and the coverage threshold, cargo test
make docs-build  # mkdocs build --strict, if the documentation changed
```

The licenses of the Rust crates built into the module are in `THIRD-PARTY-NOTICES.txt` and go into the wheels; after a change of `Cargo.lock` the file is written again with `uv run python scripts/notices.py`, otherwise `test_third_party_notices` fails.

CI runs the same on Python 3.11-3.15 and the free-threaded 3.14t and 3.15t (Linux) and on Windows and macOS for one Python version, and checks the build on the minimum Rust version 1.88. When raising the minimum Rust version, change it in `rust-version` in `Cargo.toml`, in the `msrv` job of `ci.yml` and on the installation pages of the documentation and in the README.

## What a pull request is expected to contain

- **One topic per pull request.** Unrelated changes go separately.
- **Tests.** New code is covered by tests: Rust code by the tests in `crates/`, the Python API by the tests in `tests/`, Python coverage stays at 90% or higher.
- **Documentation.** The documentation is bilingual - the English page `docs/*.md` and the Spanish page `docs/*.es.md` next to it, and `tests/test_docs.py` checks that their sections, anchors and links match, that the signatures and tables match the code, and that the examples of the pages and of README give the shown output.
- **Compatibility.** Changes to the Python API, the parses or the model format come with an explanation in the pull request description: it goes into the release notes.
- **Style.** Python code is formatted with ruff and its types are checked with mypy; Rust code is formatted with rustfmt and passes clippy without warnings (`make format`, `make lint`). Docstrings are in English in the project format (`Description`, `Arguments`, `Returns`, `Raises`, `Example`). Comments do not repeat what the code says.
- **Commits.** Messages in English, imperative mood: "Add ...", "Fix ...", "Remove ...".

The pull request description answers two questions: what was done and why. If it closes an issue, mention its number.

## Repository layout

- `crates/essyntax/` - the parser core in Rust; published on crates.io.
- `crates/essyntax-py/` - the Python module `essyntax._essyntax` built with PyO3, not published separately.
- `python/essyntax/` - the Python package over the module and the `essyntax` command.
- `tests/` - tests of the Python package; `tests/test_docs.py` checks the pages of the documentation.
- `docs/` - MkDocs (Material) documentation, `mkdocs.yml` - navigation and its Spanish translation.
- `scripts/` - `export_ud.py` downloads the UD treebanks and `train.py` trains the model, `compare.py` compares the parser with its analogues, `figures.py` draws the figures of the documentation from the model of the package (`docs/img`), `smoke.py` checks the installed package before publishing and `dev_deps.py` downloads the dev versions of its dependencies from TestPyPI for it, `notices.py` writes the licenses of the crates of the module. The versions of the packages of a script with dependencies are pinned next to it, in `*.py.lock`.
- `.github/workflows/` - CI (`ci.yml`), publishing (`publish.yml`), documentation (`docs.yml`: the site is published on a release tag).

The sdist is made of the files tracked by git (`sdist-generator = "git"`), so that `maturin build --locked` works on it with all the members of the workspace in place. It can only be made inside a git checkout: `uv build` and `python -m build` fail on an unpacked source archive, while `pip install` and `maturin build` of the sdist work anywhere.

The version lives in `pyproject.toml` and in `Cargo.toml` in the semver form (`0.1.0.dev1` is `0.1.0-dev.1`); `tests/test_package.py` checks that they match. A version tag runs `publish.yml`: wheels and sources are built once, checked on every platform and published on TestPyPI, and a version without `.devN` then goes to PyPI and the crate to crates.io. If publishing stops halfway, rerun only the failed jobs (Re-run failed jobs): a rerun skips the files already accepted and the published crate. Releases are made through GitHub Releases, changes are described in the release notes, there is no separate CHANGELOG file.
