# TTG Agent 一键打包脚本（在项目根 E:\Project\agent-platform 运行）
# 第一步：PyInstaller 产出 dist/TTG-Agent/（含 ttg.exe、"TTG Agent.exe"、_internal；spec 由 lead 维护）
# 第二步：Inno Setup 6 编译安装包到 dist/installer/TTG-Agent-Setup-0.1.0.exe
# 任一步失败立即退出非零
$ErrorActionPreference = 'Stop'

# 脚本位于 packaging/，项目根为其父目录
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

# 第一步：PyInstaller（gui extra 依赖）
uv run --extra gui pyinstaller packaging/ttg.spec --noconfirm
if ($LASTEXITCODE -ne 0) {
    Write-Error "PyInstaller 构建失败（退出码 $LASTEXITCODE）"
    exit $LASTEXITCODE
}

# 第二步：Inno Setup 编译（实际安装路径 C:\Users\15659\Tools\Inno）
& "C:\Users\15659\Tools\Inno\ISCC.exe" packaging/installer.iss
if ($LASTEXITCODE -ne 0) {
    Write-Error "Inno Setup 编译失败（退出码 $LASTEXITCODE）"
    exit $LASTEXITCODE
}

Write-Host "打包完成：dist\installer\TTG-Agent-Setup-0.1.0.exe"
