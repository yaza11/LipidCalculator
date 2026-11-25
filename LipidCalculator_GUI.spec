# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller build of the LipidCalculator GUI (LipidCalculator/gui/app.py), used locally and by
.github/workflows/build-and-release.yml:

    pyinstaller --noconfirm --clean LipidCalculator_GUI.spec

The build goes to dist/LipidCalculator_GUI/. Run it with the Python environment that has LipidCalculator's
dependencies installed, the libraries are collected from there.
"""
import glob
import importlib.util
import os
import sysconfig

from PyInstaller.utils.hooks import collect_all

NAME = 'LipidCalculator_GUI'


def _module_exists(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:  # a parent package is missing
        return False


datas = []
binaries = []
# scipy loads this lazily, PyInstaller misses it (needed in the msIO build); only in some scipy versions
hiddenimports = [m for m in ['scipy._external.array_api_compat.numpy.fft'] if _module_exists(m)]

# optional imports of the dependencies (rdkit, pandas, tqdm, ...) that the GUI does not need: kept out if they happen
# to be installed (dev environment), so local builds match the CI build. duckdb is the [table] extra, not in the GUI
EXCLUDES = ['IPython', 'jedi', 'parso', 'ipykernel', 'ipywidgets', 'notebook', 'pytest', 'sqlalchemy', 'greenlet',
            'duckdb']

# data files and lazily imported submodules. LipidCalculator is collected from the source folder (pathex), so files
# that are not part of the package (see MANIFEST.in) are excluded here as well
_exclude_datas = {'LipidCalculator': ['**/lipid_building_blocks.html']}
for package in ['LipidCalculator', 'IsoSpecPy']:
    package_datas, package_binaries, package_hiddenimports = collect_all(
        package, exclude_datas=_exclude_datas.get(package))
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
    excludes=EXCLUDES,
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
