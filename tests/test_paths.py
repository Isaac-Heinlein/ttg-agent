"""用户数据目录测试：TTG_HOME 覆盖、冻结默认、开发零回归、演示库补齐。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from agent import paths


def test_dev_home_is_cwd(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """开发模式用户目录即当前目录，与既有行为一致。"""
    monkeypatch.delenv("TTG_HOME", raising=False)
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    monkeypatch.chdir(tmp_path)
    assert paths.home_dir() == tmp_path
    assert paths.env_file() == tmp_path / ".env"
    assert paths.db_path() == tmp_path / "data" / "agent.db"
    assert paths.demo_db_path() == tmp_path / "data" / "demo.db"
    assert paths.default_workspace() == tmp_path / "workspace"


def test_ttg_home_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """TTG_HOME 在任何模式下优先。"""
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setenv("TTG_HOME", str(tmp_path / "custom"))
    assert paths.home_dir() == (tmp_path / "custom").resolve()


def test_frozen_default_localappdata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    r"""冻结后默认 %LOCALAPPDATA%\TTG Agent。"""
    monkeypatch.delenv("TTG_HOME", raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert paths.home_dir() == tmp_path / paths.APP_DIR_NAME


def test_ensure_demo_db_copies_and_keeps(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """首跑从随包资源补演示库；已存在文件不覆盖。"""
    monkeypatch.setenv("TTG_HOME", str(tmp_path))
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    paths.ensure_demo_db()
    target = paths.demo_db_path()
    assert target.is_file()
    source = Path(paths.__file__).resolve().parents[2] / "data" / "demo.db"
    assert target.read_bytes() == source.read_bytes()
    target.write_bytes(b"marker")
    paths.ensure_demo_db()
    assert target.read_bytes() == b"marker"
