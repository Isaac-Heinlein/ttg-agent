"""图形界面入口：进程内 Web 服务 + pywebview 原生窗口。

窗口用系统 WebView2 渲染本机单页界面，无浏览器地址栏；服务跑在守护线程，
窗口关闭即停服退出。服务固定用随机空闲端口：Windows 允许多进程同绑一端口，
固定端口会使连接落到既有服务（如开发期 --web），故不与任何固定端口共存。
"""

from __future__ import annotations

import ctypes
import threading

import webview

from agent.config import ConfigError, load_config
from agent.web import create_server


def main() -> int:
    """启动 Web 服务线程并打开原生窗口；窗口关闭后停服返回 0。"""
    try:
        config = load_config()
    except ConfigError as exc:
        ctypes.windll.user32.MessageBoxW(0, str(exc), "TTG Agent 配置错误", 0x10)
        return 1
    server = create_server(config, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{port}/"
    webview.create_window("TTG Agent", url, width=1280, height=860, min_size=(960, 640))
    try:
        webview.start()
    finally:
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
