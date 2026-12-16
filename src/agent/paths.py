r"""用户数据目录：安装后配置/数据库/工作区落到 TTG_HOME。

开发模式保持当前目录（零回归）；冻结（PyInstaller）后默认
``%LOCALAPPDATA%\\TTG Agent``；任何模式下 ``TTG_HOME`` 环境变量可覆盖。
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

APP_DIR_NAME = "TTG Agent"


def is_frozen() -> bool:
    """是否运行在 PyInstaller 冻结后的 exe 中。"""
    return bool(getattr(sys, "frozen", False))


def home_dir() -> Path:
    """用户数据根目录：TTG_HOME 优先，冻结默认本地应用数据，否则当前目录。"""
    override = os.environ.get("TTG_HOME", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    if is_frozen():
        base = os.environ.get("LOCALAPPDATA", "").strip()
        if base:
            return Path(base) / APP_DIR_NAME
        return Path.home() / "AppData" / "Local" / APP_DIR_NAME
    return Path.cwd()


def env_file() -> Path:
    """配置文件（.env）路径。"""
    return home_dir() / ".env"


def data_dir() -> Path:
    """数据目录（会话库与演示库）。"""
    return home_dir() / "data"


def db_path() -> Path:
    """会话数据库路径。"""
    return data_dir() / "agent.db"


def demo_db_path() -> Path:
    """sql_query 演示数据库路径。"""
    return data_dir() / "demo.db"


def default_workspace() -> Path:
    """默认工作区目录。"""
    return home_dir() / "workspace"


def _bundled_demo_db() -> Path | None:
    """随包演示库：冻结取解包资源，开发取项目 data/demo.db；不存在返回 None。"""
    if is_frozen():
        base = Path(str(getattr(sys, "_MEIPASS", "")))
        candidate = base / "data" / "demo.db"
    else:
        candidate = Path(__file__).resolve().parents[2] / "data" / "demo.db"
    return candidate if candidate.is_file() else None


def ensure_demo_db() -> None:
    """首跑把随包演示库补到用户数据目录；已存在或无资源时不动。"""
    target = demo_db_path()
    if target.exists():
        return
    source = _bundled_demo_db()
    if source is None:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
