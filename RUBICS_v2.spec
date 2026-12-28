# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller build specification for RUBICS v2.0.0.

Build with:
    pyinstaller RUBICS_v2.spec
"""

block_cipher = None

a = Analysis(
    ["run_rubics.py"],
    pathex=[],
    binaries=[],
    datas=[
        ("data/cpi.csv", "data"),
        ("data/exchr.csv", "data"),
        ("data/econ_codes.csv", "data"),
        ("data/RUBICS ICON.ico", "data"),
    ],
    hiddenimports=[
        "scipy.special._cdflib",
        "matplotlib.backends.backend_tkagg",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name="RUBICS_v2.0.0",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon="data/RUBICS ICON.ico",
)
