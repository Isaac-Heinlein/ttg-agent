"""PyInstaller spec：单目录双 exe（ttg 控制台 / TTG Agent 窗口）。"""

import os

from PyInstaller.utils.hooks import collect_all, collect_submodules

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))

datas = [
    (os.path.join(ROOT, "web"), "web"),
    (os.path.join(ROOT, "data", "demo.db"), "data"),
]
binaries = []
hiddenimports = []
for pkg in ("webview", "pythonnet", "clr_loader"):
    pkg_datas, pkg_binaries, pkg_hidden = collect_all(pkg)
    datas += pkg_datas
    binaries += pkg_binaries
    hiddenimports += pkg_hidden
# 工具经 importlib 动态扫描加载，静态分析收集不到，须显式全收
hiddenimports += collect_submodules("agent")

a = Analysis(
    [os.path.join(SPECPATH, "entry.py")],
    pathex=[os.path.join(ROOT, "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[os.path.join(SPECPATH, "rthook_utf8.py")],
    excludes=[],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe_tui = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ttg",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    icon=os.path.join(SPECPATH, "icon", "ttg.ico"),
)
exe_gui = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="TTG Agent",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    icon=os.path.join(SPECPATH, "icon", "ttg.ico"),
)
coll = COLLECT(
    exe_tui,
    exe_gui,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="TTG-Agent",
)
