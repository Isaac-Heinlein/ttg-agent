"""运行时钩子：Windows 重定向场景标准输出/错误强制 UTF-8，防 GBK 乱码。"""

import sys

if sys.platform == "win32":
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            _stream.reconfigure(encoding="utf-8")
