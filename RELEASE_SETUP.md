# Release setup for LipidCalculator: GitHub Actions, PyPI, standalone GUI

Instructions to give LipidCalculator the same release pipeline as msIO: on every `v*` tag, GitHub Actions builds a
Windows executable of the GUI, attaches it to a GitHub release and uploads the package to PyPI. Every push to
`master` and every pull request builds everything without publishing, so problems show up before a release.

The msIO versions of these files are the reference: `.github/workflows/build-exe.yml`, `LipidAnnotations.spec`,
`msIO/gui/_gui_log.py`, `setup.py`, `pyproject.toml`.

> **Read section 0 before pushing anything.** The local LipidCalculator (0.4.0, 28 commits ahead of GitHub) is
> restructured, and msIO still imports the old module paths of 0.3.7.

---

## 0. Compatibility with msIO: order of the steps

State as of 2026-11-25:

| | LipidCalculator on GitHub | LipidCalculator local |
|---|---|---|
| Version | 0.3.7 | 0.4.0 (28 unpushed commits) |
| Imports msIO | yes (`isotopes/isotope_pattern.py`, ...) | no |
| Python | ≥ 3.10 | ≥ 3.11 (`typing.Self`) |

msIO imports these 0.3.7 paths, which no longer exist in 0.4.0:

```
LipidCalculator.util.spectrum            (recursively_merge_peaks_to_resolution)
LipidCalculator.isotopes.isotope_pattern (IsotopePattern)
LipidCalculator.rdkit.plotting           (mplt_mol)
LipidCalculator.rdkit.adduct.parser      (get_mz_from_M_and_adduct)
LipidCalculator.compound_creation.formula_parser, compound_groups.common_fragments, gui.ipl_gui, gui.common
```

msIO's exe build and its README install `pip install git+https://github.com/yaza11/LipidCalculator.git`, i.e.
whatever is on `master`. **As soon as 0.4.0 is pushed, msIO breaks.** Good news: 0.4.0 no longer imports msIO, so
the circular dependency is gone and LipidCalculator can go to PyPI on its own.

Recommended order:

1. **Freeze the old version for msIO.** Before pushing 0.4.0, tag the commit that is on GitHub now and push only the
   tag (it has no workflow yet, so nothing gets published):
   ```bash
   git tag v0.3.7 origin/master
   git push origin v0.3.7
   ```
   In msIO, pin that tag in the README install command and in the `pip install git+...` line of
   `.github/workflows/build-exe.yml`:
   `pip install git+https://github.com/yaza11/LipidCalculator.git@v0.3.7`
2. **Push LipidCalculator 0.4.0** with the pipeline below and publish it to PyPI (sections 1 to 6).
3. **Port msIO to the 0.4.0 API** (new import paths), then in msIO: add `LipidCalculator>=0.4` to `install_requires`,
   raise `python_requires` to `>=3.11`, remove the LipidCalculator check in `msIO/__init__.py`, the `pip install git+...`
   line in the workflow and the manual install step in the README. Release a new msIO version.

---

## 1. Version in one place

msIO keeps its version in `msIO/_version.py`, read by `setup.py`, shown in the GUI and checked against the tag by the
workflow. Same here:

`LipidCalculator/_version.py`
```python
# single place of the version: read by setup.py, checked against the git tag by the release workflow
__version__ = '0.4.0'
```

Optionally export it in `LipidCalculator/__init__.py` (`from ._version import __version__`) and show it in the GUI
title (`self.title(f'LipidCalculator {__version__}')` in `gui/app.py`).

## 2. Package metadata: `setup.py` and `pyproject.toml`

`pyproject.toml` (new, tells build tools to use setuptools):
```toml
[build-system]
requires = ["setuptools>=61", "wheel"]
build-backend = "setuptools.build_meta"
```

`setup.py`:
```python
import os
import re

from setuptools import setup, find_packages

HERE = os.path.dirname(os.path.abspath(__file__))

# read the version without importing LipidCalculator and its dependencies
with open(os.path.join(HERE, 'LipidCalculator', '_version.py')) as f:
    version = re.search(r"__version__\s*=\s*['\"]([^'\"]+)['\"]", f.read()).group(1)

# the README is the project page on PyPI
with open(os.path.join(HERE, 'README.md'), encoding='utf-8') as f:
    long_description = f.read()

setup(
    name='LipidCalculator',
    version=version,
    url='https://github.com/yaza11/LipidCalculator',
    author='Yannick Zander',
    author_email='yannick.zander@gmail.com',
    description='Toolbox for dealing with Intact polar lipids (IPLs)',
    long_description=long_description,
    long_description_content_type='text/markdown',
    license='MIT',  # check: same license as the LICENSE file (there is none in the repo yet, add one)
    classifiers=[
        'Programming Language :: Python :: 3',
        'Operating System :: OS Independent',
        'Topic :: Scientific/Engineering :: Chemistry',
    ],
    python_requires='>=3.11',
    install_requires=['numpy', 'matplotlib', 'pandas', 'rdkit', 'tqdm', 'IsoSpecPy', 'scipy', 'pygoslin'],
    # formulas/table (formula database) is the only user of duckdb: pip install LipidCalculator[table]
    extras_require={'table': ['duckdb']},
    packages=find_packages(include=['LipidCalculator', 'LipidCalculator.*']),
    include_package_data=True,  # data files listed in MANIFEST.in
    entry_points={'gui_scripts': ['lipidcalculator-gui = LipidCalculator.gui.app:main']},
)
```

Changes compared to the current `setup.py` and why:

- **Dependencies match the imports of 0.4.0:**
  - `duckdb` is imported (`formulas/table/`) but not installed, so it becomes an extra.
  - `sympy` and `requests` are no longer imported anywhere, so they are dropped.
  - Check this again before releasing: `grep -rhoE "^\s*(from|import) \w+" --include=*.py LipidCalculator | sort -u`.
- **Dropped the msIO comments** (`# 'msIO'` and `# pip install git+...msIO`): 0.4.0 no longer needs msIO.
- **Data files:** `MANIFEST.in` + `include_package_data=True` already bring the data files (`chemistry/data`,
  `structures/data`, `explorer/templates`) into the wheel. Verify after building (section 6).
- **`requirements.txt`** is outdated (it lists `msIO~=0.0.24`, `SQLAlchemy`). Delete it or bring it in line with
  `install_requires`; it is not used by the build.
- **`.gitignore`** has `dists/` but not `dist/`, the output folder of `python -m build` and PyInstaller. Add `dist/`.

## 3. Standalone GUI: stdout / stderr in the windowed exe

A windowed PyInstaller exe has no console: `sys.stdout` / `sys.stderr` are `None`, so `print()`, tqdm, logging and
tracebacks of exceptions in tk callbacks crash or vanish. msIO redirects them to a log file.

`LipidCalculator/gui/_gui_log.py` (copy of msIO's, only the log file name differs):
```python
"""
Give windowed executables a stdout / stderr.

Windowed PyInstaller builds (--windowed) and pythonw have no console: sys.stdout / sys.stderr are None, so print(),
tqdm, logging and tracebacks of exceptions in tk callbacks would fail ("'NoneType' object has no attribute 'write'")
or vanish. Both streams are redirected to a log file in the user's home directory (devnull if that is not writable).

Used in two ways:
    - as PyInstaller runtime hook (LipidCalculator_GUI.spec), runs before any other import in the exe
    - imported first by every GUI entry module, covers pythonw and running the modules without PyInstaller

Only uses the standard library and is idempotent, so running it twice does no harm.
"""
import os
import sys

LOG_FILE = os.path.join(os.path.expanduser("~"), "LipidCalculator_gui.log")


def _open_log():
    try:
        return open(LOG_FILE, "a", buffering=1, encoding="utf-8", errors="replace")
    except OSError:
        return open(os.devnull, "w")


if sys.stdout is None or sys.stderr is None:
    _log = _open_log()
    if sys.stdout is None:
        sys.stdout = _log
    if sys.stderr is None:
        sys.stderr = _log
```

Make it the **first import** of every GUI module that can be started on its own (all with `if __name__ == '__main__'`):
`gui/app.py`, `gui/adduct.py`, `gui/formula.py`, `gui/ipl.py`, `gui/isotope.py`:
```python
# noinspection PyUnresolvedReferences
import LipidCalculator.gui._gui_log  # noqa: F401  (must stay first)
```
(Below the module docstring, above all other imports.) The `lipidcalculator-gui` entry point starts `gui/app.py`, so it
is covered too.

## 4. PyInstaller spec: `LipidCalculator_GUI.spec`

One spec file holds all build options, used both locally and by the workflow, so the two can't drift apart (in msIO they
did: the CI exe had no Guide tab and a misplaced IsoSpec library).

```python
# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller build of the LipidCalculator GUI (LipidCalculator/gui/app.py), used locally and by
.github/workflows/build-and-release.yml:

    pyinstaller --noconfirm --clean LipidCalculator_GUI.spec

The build goes to dist/LipidCalculator_GUI/. Run it with the Python environment that has LipidCalculator's
dependencies installed, the libraries are collected from there.
"""
import glob
import os
import sysconfig

from PyInstaller.utils.hooks import collect_all

NAME = 'LipidCalculator_GUI'

datas = []
binaries = []
# scipy loads this lazily, PyInstaller misses it (needed in the msIO build, harmless if unused)
hiddenimports = ['scipy._external.array_api_compat.numpy.fft']

# data files (MANIFEST.in) and lazily imported submodules
for package in ['LipidCalculator', 'IsoSpecPy']:
    package_datas, package_binaries, package_hiddenimports = collect_all(package)
    datas += package_datas
    binaries += package_binaries
    hiddenimports += package_hiddenimports

# IsoSpecPy loads its C library (IsoSpecCppPy*.dll / .pyd / .so) with cffi at runtime, PyInstaller can't see it.
# IsoSpecPy searches its own folder and the folder above it, so it goes to the bundle root. Depending on the
# IsoSpecPy version it is in site-packages, site-packages/bin or site-packages/IsoSpecPy.
_site_packages = sysconfig.get_paths()['purelib']
_isospec_libs = sorted({
    path
    for pattern in ['IsoSpecCppPy*', os.path.join('*', 'IsoSpecCppPy*')]
    for path in glob.glob(os.path.join(_site_packages, pattern))
    if path.endswith(('.dll', '.pyd', '.so', '.dylib'))
})
if not _isospec_libs:
    raise SystemExit(f'IsoSpecCppPy library not found in {_site_packages}, is IsoSpecPy installed?')
binaries += [(path, '.') for path in _isospec_libs]


a = Analysis(
    [os.path.join(SPECPATH, 'LipidCalculator', 'gui', 'app.py')],
    pathex=[SPECPATH],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    # windowed exe has no stdout / stderr, redirect them to a log file before anything else is imported
    runtime_hooks=[os.path.join(SPECPATH, 'LipidCalculator', 'gui', '_gui_log.py')],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name=NAME,
)
```

Notes:
- `gui/app.py` already ends with `if __name__ == '__main__': main()`, so it works as the entry script.
- If a GUI module reads files relative to its own `__file__` (like msIO's Guide tab), check that they end up in the
  bundle. Files inside the `LipidCalculator` package are covered by `collect_all`.
- In msIO, `.gitignore` excludes `*.spec`. LipidCalculator's `.gitignore` doesn't, but check with
  `git check-ignore -v LipidCalculator_GUI.spec` before committing.

## 5. Workflow: `.github/workflows/build-and-release.yml`

```yaml
name: Build and release

on:
  push:
    branches: [master]
    tags: ["v*"]
  pull_request:
    branches: [master]
  workflow_dispatch:

permissions:
  contents: write

jobs:
  # Python package (sdist + wheel) for PyPI, built on every run so packaging errors show up early
  dist:
    runs-on: ubuntu-latest

    steps:
      - uses: actions/checkout@v4

      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"

      - name: Check that the tag matches LipidCalculator/_version.py
        if: startsWith(github.ref, 'refs/tags/')
        run: |
          version=$(python -c "import runpy; print(runpy.run_path('LipidCalculator/_version.py')['__version__'])")
          if [ "v$version" != "${GITHUB_REF_NAME}" ]; then
            echo "::error::Tag ${GITHUB_REF_NAME} does not match version $version in LipidCalculator/_version.py"
            exit 1
          fi

      - name: Build sdist and wheel
        run: |
          python -m pip install --upgrade pip build twine
          python -m build
          python -m twine check --strict dist/*

      - name: Upload Python package
        uses: actions/upload-artifact@v4
        with:
          name: python-package
          path: dist/
          if-no-files-found: error

  build:
    runs-on: windows-latest

    strategy:
      fail-fast: false
      matrix:
        include:
          - name: LipidCalculator_GUI  # must match NAME in LipidCalculator_GUI.spec

    steps:
      - uses: actions/checkout@v4

      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"

      - name: Install dependencies
        run: |
          python -m pip install --upgrade pip
          pip install . pyinstaller

      # all build options (data files, IsoSpec library, runtime hook, ...) are in the spec, shared with local builds
      - name: Build executable
        run: python -m PyInstaller --noconfirm --clean LipidCalculator_GUI.spec

      - name: Zip build for release
        if: startsWith(github.ref, 'refs/tags/')
        shell: pwsh
        run: |
          Compress-Archive `
            -Path "dist/${{ matrix.name }}" `
            -DestinationPath "${{ matrix.name }}-windows.zip"

      - name: Upload build artifact
        uses: actions/upload-artifact@v4
        with:
          name: ${{ matrix.name }}
          path: dist/${{ matrix.name }}
          if-no-files-found: error

      - name: Upload release ZIP
        if: startsWith(github.ref, 'refs/tags/')
        uses: actions/upload-artifact@v4
        with:
          name: release-${{ matrix.name }}
          path: ${{ matrix.name }}-windows.zip
          if-no-files-found: error

  release:
    needs: [dist, build]
    if: startsWith(github.ref, 'refs/tags/')
    runs-on: ubuntu-latest

    steps:
      - name: Download release ZIPs
        uses: actions/download-artifact@v4
        with:
          pattern: release-*
          path: release-assets
          merge-multiple: true

      - name: Publish GitHub Release
        uses: softprops/action-gh-release@v3
        with:
          files: release-assets/*.zip
          generate_release_notes: true

  # Upload to PyPI via trusted publishing (no token needed). Needs a (pending) publisher on pypi.org for
  # repository yaza11/LipidCalculator, workflow build-and-release.yml and environment "pypi". Only after the exe
  # built, so a release is published everywhere or nowhere; PyPI never accepts the same version twice.
  pypi:
    needs: [dist, build]
    if: startsWith(github.ref, 'refs/tags/')
    runs-on: ubuntu-latest
    environment:
      name: pypi
      url: https://pypi.org/p/LipidCalculator
    permissions:
      id-token: write

    steps:
      - name: Download Python package
        uses: actions/download-artifact@v4
        with:
          name: python-package
          path: dist/

      - name: Publish to PyPI
        uses: pypa/gh-action-pypi-publish@release/v1
```

Differences to msIO's workflow: no LipidCalculator install step (it's the package itself), the workflow file name, the
exe name and the version file.

Optional: the repo has tests (`pytest.ini`, `tests/`). To run them on every push, add to the `dist` job before
building: `pip install . pytest` and `pytest`. Do this only if the tests run without local data files.

## 6. Check locally before the first tag

```bash
# Python package: builds, passes PyPI's checks, contains the data files and nothing else
python -m pip install build twine
python -m build
python -m twine check --strict dist/*
python -c "import zipfile,glob; n=zipfile.ZipFile(glob.glob('dist/*.whl')[0]).namelist(); print(sorted({x.split('/')[0] for x in n})); print([x for x in n if not x.endswith('.py')])"

# exe: builds and starts (window title "LipidCalculator")
pip install pyinstaller
pyinstaller --noconfirm --clean LipidCalculator_GUI.spec
dist/LipidCalculator_GUI/LipidCalculator_GUI.exe
```

The wheel should contain only `LipidCalculator` and `lipidcalculator-<version>.dist-info`, plus the data files from
`chemistry/data`, `structures/data` and `explorer/templates`. In the exe, try the isotope pattern tab: it needs the
IsoSpec library, which only loads when first used.

## 7. One-time setup on PyPI and the release

1. On pypi.org: *Account settings → Publishing → Add a new pending publisher*:

   | Field | Value |
   |---|---|
   | PyPI project name | `LipidCalculator` |
   | Owner | `yaza11` |
   | Repository name | `LipidCalculator` |
   | Workflow name | `build-and-release.yml` |
   | Environment name | `pypi` |

   The name `LipidCalculator` was free on PyPI on 2026-11-25.
2. Update the README install section to `pip install LipidCalculator`. Mention the Windows exe on the releases page
   and `pip install LipidCalculator[table]` for the formula database.
3. Commit, push, check that the workflow run on `master` is green (the package and exe build, nothing is published).
4. Tag the version from `_version.py` and push the tag: `git tag v0.4.0 && git push origin v0.4.0`.

PyPI never accepts the same version twice. To fix a broken release, bump the version and tag again.
