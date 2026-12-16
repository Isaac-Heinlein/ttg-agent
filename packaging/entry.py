"""PyInstaller 统一入口：按 exe 名或 --gui 分派 TUI 与 GUI。"""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> int:
    """Exe 名为 TTG Agent 或带 --gui 时跑图形界面，否则跑命令行。"""
    exe = Path(sys.executable).stem.lower()
    if exe == "ttg agent" or "--gui" in sys.argv:
        from agent.gui import main as gui_main

        return gui_main()
    from agent.__main__ import main as cli_main

    return cli_main()


if __name__ == "__main__":
    raise SystemExit(main())
