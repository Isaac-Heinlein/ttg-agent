"""TTG Agent 图标重绘脚本（可重复运行）。

参考 79x63 参考图的块状紧缩比例，在 1024x1024 画布上用几何矩形重绘
直角、平切端、无圆角的 TTG 三字母（等宽、间距均匀），再高质量下采样导出：
  icon/ttg.ico   （16/24/32/48/64/128/256 多尺寸）
  icon/ttg.png   （256）
  icon/preview.png（512，供自查对比）

配色：背景 #593EFF，字母 #FFCDD8。
运行：捆绑 Python（自带 Pillow）执行本文件即可，产物覆盖写入。
"""

from pathlib import Path

from PIL import Image, ImageDraw

# 精确配色
BG = (0x59, 0x3E, 0xFF)  # #593EFF 紫底
FG = (0xFF, 0xCD, 0xD8)  # #FFCDD8 粉字

CANVAS = 1024
# 字母整体高度约占画面 62%、总宽约 84%，居中留白（用户微调：往中间缩）
H = 640
TOP = (CANVAS - H) // 2
# 三字母等宽 W、均匀间距 G；总宽 3W+2G 居中
W = 262
GAP = 36
TOTAL = 3 * W + 2 * GAP
LEFT = (CANVAS - TOTAL) // 2
# 笔画：横 bar 厚 T（≈0.205H）、竖 bar 宽 S（≈0.17H），参照参考图
T = 131
S = 108
# G 中部向内短横：厚度与内伸长度
SPUR_T = 98
SPUR_LEN = 132

ICO_SIZES = [16, 24, 32, 48, 64, 128, 256]


def draw_t(d: ImageDraw.ImageDraw, x: int) -> None:
    """T = 顶横 bar + 中竖 bar（直角平切）。"""
    y0, y1 = TOP, TOP + H
    d.rectangle([x, y0, x + W, y0 + T], fill=FG)  # 顶横
    sx = x + (W - S) // 2
    d.rectangle([sx, y0, sx + S, y1], fill=FG)  # 中竖


def draw_g(d: ImageDraw.ImageDraw, x: int) -> None:
    """G = 直角 C 形 + 右侧竖 bar + 中部向内短横 bar。"""
    y0, y1 = TOP, TOP + H
    d.rectangle([x, y0, x + W, y0 + T], fill=FG)  # C 顶横
    d.rectangle([x, y0, x + S, y1], fill=FG)  # C 左竖
    d.rectangle([x, y1 - T, x + W, y1], fill=FG)  # C 底横
    mid = y0 + int(H * 0.474)  # 中部略偏上，参照参考图
    sy = mid - SPUR_T // 2
    d.rectangle([x + W - S, sy, x + W, y1], fill=FG)  # 右竖（中部到底）
    d.rectangle([x + W - SPUR_LEN, sy, x + W, sy + SPUR_T], fill=FG)  # 向内短横


def main() -> None:
    """绘制母版并下采样导出 ico/png/preview 三产物。"""
    here = Path(__file__).resolve().parent
    out = here / "icon"
    out.mkdir(parents=True, exist_ok=True)

    master = Image.new("RGB", (CANVAS, CANVAS), BG)
    d = ImageDraw.Draw(master)
    x = LEFT
    draw_t(d, x)
    draw_t(d, x + W + GAP)
    draw_g(d, x + 2 * (W + GAP))

    # 高质量下采样导出各产物
    master.resize((512, 512), Image.LANCZOS).save(out / "preview.png")
    master.resize((256, 256), Image.LANCZOS).save(out / "ttg.png")
    master.save(out / "ttg.ico", sizes=[(s, s) for s in ICO_SIZES])
    print("已导出:", out / "ttg.ico", out / "ttg.png", out / "preview.png")


if __name__ == "__main__":
    main()
