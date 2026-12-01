"""実測シート（12/1）用：本部棟の公開版の写真に、測る場所の印を書き込む。

元の写真は触らない（公開版 data/photos/public_full から読むだけ）。出力は out/jissoku/。
座標は元の写真の幅・高さに対する割合（0〜1）。モデルの値は書かない（答えを知らずに測るため）。
"""
import glob
import math
import os
import sys

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out", "jissoku")
W_OUT = 1000
TAPE = (242, 194, 0)
INK = (30, 24, 0)
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GREY = (205, 210, 208)

FONT_B = "C:/Windows/Fonts/meiryob.ttc"


def font(size):
    return ImageFont.truetype(FONT_B, size)


def pubs():
    files = glob.glob(os.path.join(ROOT, "data", "photos", "public_full", "**", "*.jpg"), recursive=True)
    return {os.path.splitext(os.path.basename(f))[0]: f for f in files}


class Canvas:
    def __init__(self, path, crop):
        im = Image.open(path).convert("RGB")
        self.w0, self.h0 = im.size
        x0, y0, x1, y1 = crop
        self.crop = crop
        c = im.crop((int(x0 * self.w0), int(y0 * self.h0), int(x1 * self.w0), int(y1 * self.h0)))
        s = W_OUT / c.width
        self.im = c.resize((W_OUT, int(c.height * s)), Image.LANCZOS)
        self.d = ImageDraw.Draw(self.im)

    def p(self, x, y):
        x0, y0, x1, y1 = self.crop
        return ((x - x0) / (x1 - x0) * self.im.width, (y - y0) / (y1 - y0) * self.im.height)

    def line(self, a, b, color=TAPE, width=6, dash=False):
        pts = [a, b]
        if dash:
            n = max(2, int(math.dist(a, b) // 22))
            for i in range(0, n, 2):
                s = (a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n)
                e = (a[0] + (b[0] - a[0]) * (i + 1) / n, a[1] + (b[1] - a[1]) * (i + 1) / n)
                self.d.line([s, e], fill=BLACK, width=width + 4)
                self.d.line([s, e], fill=color, width=width)
            return
        self.d.line(pts, fill=BLACK, width=width + 4)
        self.d.line(pts, fill=color, width=width)

    def head(self, tip, frm, color=TAPE, size=20):
        ang = math.atan2(tip[1] - frm[1], tip[0] - frm[0])
        pts = [tip,
               (tip[0] - size * math.cos(ang - 0.45), tip[1] - size * math.sin(ang - 0.45)),
               (tip[0] - size * math.cos(ang + 0.45), tip[1] - size * math.sin(ang + 0.45))]
        self.d.polygon(pts, fill=color, outline=BLACK, width=2)

    def tick(self, pt, ang, color=TAPE, length=16):
        dx, dy = -math.sin(ang) * length, math.cos(ang) * length
        self.line((pt[0] - dx, pt[1] - dy), (pt[0] + dx, pt[1] + dy), color, 5)

    def measure(self, a, b, label, at="above", dash=False, one_way=False):
        """端に印のある両矢印。a, b は割合の座標。"""
        A, B = self.p(*a), self.p(*b)
        self.line(A, B, dash=dash)
        ang = math.atan2(B[1] - A[1], B[0] - A[0])
        if not one_way:
            self.head(A, B)
            self.tick(A, ang)
        self.head(B, A)
        self.tick(B, ang)
        mid = ((A[0] + B[0]) / 2, (A[1] + B[1]) / 2)
        self.chip(label, mid, at)

    def bracket(self, a, b, label, at="above"):
        A, B = self.p(*a), self.p(*b)
        self.line(A, B, width=5)
        ang = math.atan2(B[1] - A[1], B[0] - A[0])
        self.tick(A, ang, length=14)
        self.tick(B, ang, length=14)
        self.chip(label, ((A[0] + B[0]) / 2, (A[1] + B[1]) / 2), at)

    def box(self, a, b, label, at="below", lead=None):
        A, B = self.p(*a), self.p(*b)
        self.d.rectangle([A, B], outline=BLACK, width=7)
        self.d.rectangle([A, B], outline=TAPE, width=4)
        mid = ((A[0] + B[0]) / 2, B[1] if at == "below" else A[1])
        self.chip(label, mid, at, lead=lead)

    def chip(self, text, anchor, at="above", lead=None, fill=TAPE, ink=INK, size=30):
        f = font(size)
        tw, th = self.d.textbbox((0, 0), text, font=f)[2:]
        pad = 8
        bw, bh = tw + pad * 2, th + pad * 2
        ax, ay = anchor
        gap = 14
        if lead is not None:  # 札をずらして、線で結ぶ
            cx, cy = self.p(*lead)
            self.line(anchor, (cx, cy), width=3)
            x, y = cx - bw / 2, cy - bh / 2
        elif at == "above":
            x, y = ax - bw / 2, ay - gap - bh
        elif at == "below":
            x, y = ax - bw / 2, ay + gap
        elif at == "right":
            x, y = ax + gap, ay - bh / 2
        else:  # left
            x, y = ax - gap - bw, ay - bh / 2
        x = min(max(4, x), self.im.width - bw - 4)
        y = min(max(4, y), self.im.height - bh - 4)
        self.d.rounded_rectangle([x, y, x + bw, y + bh], radius=8, fill=fill, outline=BLACK, width=3)
        self.d.text((x + pad, y + pad - 2), text, fill=ink, font=f)

    def note(self, text, anchor, lead=None):
        self.chip(text, anchor, lead=lead, fill=WHITE, ink=BLACK, size=26)

    def save(self, name):
        os.makedirs(OUT, exist_ok=True)
        path = os.path.join(OUT, name)
        self.im.save(path, quality=82, optimize=True, progressive=True)
        print(name, self.im.size, os.path.getsize(path) // 1024, "KB")


def riser_inset(c, x, y, scale=1.0):
    """段の高さの測り方の小さな図。"""
    d = c.d
    s = scale
    w, h = int(330 * s), int(250 * s)
    d.rounded_rectangle([x, y, x + w, y + h], radius=10, fill=WHITE, outline=BLACK, width=3)
    d.text((x + 14 * s, y + 10 * s), "段の高さ", fill=BLACK, font=font(int(24 * s)))
    d.text((x + 14 * s, y + 42 * s), "段の上の面→次の段の上の面", fill=BLACK, font=font(int(20 * s)))
    top = y + 80 * s
    pts = [(x + 30 * s, top + 150 * s), (x + 30 * s, top + 110 * s), (x + 120 * s, top + 110 * s), (x + 120 * s, top + 60 * s),
           (x + 210 * s, top + 60 * s), (x + 210 * s, top + 10 * s), (x + 300 * s, top + 10 * s), (x + 300 * s, top + 150 * s)]
    d.polygon(pts, fill=GREY, outline=BLACK, width=3)
    ax = x + 80 * s
    d.line([(ax - 10 * s, top + 60 * s), (x + 120 * s, top + 60 * s)], fill=BLACK, width=2)
    c.line((ax, top + 60 * s), (ax, top + 110 * s), width=4)
    c.head((ax, top + 60 * s), (ax, top + 110 * s), size=12)
    c.head((ax, top + 110 * s), (ax, top + 60 * s), size=12)


def main():
    P = pubs()

    # 1. 正面（玄関のまわり）
    c = Canvas(P["本部棟正面"], (0.0, 0.43, 0.56, 0.68))
    c.measure((0.070, 0.522), (0.262, 0.522), "F1① 右の縁→右の縁")
    c.measure((0.262, 0.522), (0.462, 0.522), "F1②")
    c.bracket((0.024, 0.575), (0.068, 0.575), "F2", at="right")
    c.bracket((0.417, 0.575), (0.461, 0.575), "F2", at="above")
    c.chip("測らない（前に測った柱）", c.p(0.244, 0.568), at="above", fill=WHITE, ink=BLACK, size=24)
    c.line(c.p(0.025, 0.489), c.p(0.462, 0.489), dash=True)
    c.chip("F3 長さ（飛ばして可）", c.p(0.10, 0.489), lead=(0.10, 0.458))
    c.note("F3 出：ガラスの壁の足元→柱の表の線（床で）", c.p(0.36, 0.620), lead=(0.375, 0.458))
    c.box((0.273, 0.600), (0.311, 0.618), "F7 銘板", lead=(0.20, 0.594))
    c.box((0.042, 0.612), (0.200, 0.631), "F5 植え込み", at="below")
    c.box((0.242, 0.616), (0.320, 0.633), "F6 植え込み", at="below")
    c.box((0.320, 0.620), (0.416, 0.634), "F4 段", lead=(0.505, 0.600))
    c.save("1_front.jpg")

    # 2. 東の大階段（ピロティの前）
    c = Canvas(P["PXL_20261103_042734715"], (0.12, 0.42, 0.88, 1.0))
    c.measure((0.31, 0.812), (0.71, 0.812), "F8 幅（飛ばして可）", at="above")
    c.measure((0.52, 0.99), (0.52, 0.79), "F8 奥行き：手前の段→一番上の段", at="right")
    c.save("2_east_stairs.jpg")

    # 3. デッキへ上がる階段
    c = Canvas(P["PXL_20261105_063029997"], (0.0, 0.30, 1.0, 1.0))
    c.measure((0.55, 0.95), (0.60, 0.57), "ここを上がるとデッキ", at="right", one_way=True)
    c.save("3_to_deck.jpg")

    # 4. デッキ（2 階の歩廊）
    c = Canvas(P["PXL_20261103_043826814"], (0.0, 0.52, 0.72, 0.98))
    c.measure((0.258, 0.70), (0.553, 0.70), "D1 左の縁→左の縁", at="above")
    c.bracket((0.247, 0.785), (0.305, 0.785), "D2", at="left")
    c.measure((0.316, 0.845), (0.552, 0.845), "D3 ガラスの幅", at="above")
    c.save("4_deck.jpg")

    # 5. 北の翼の西面（通用口の側）
    c = Canvas(P["PXL_20261103_043055592"], (0.0, 0.52, 1.0, 0.94))
    c.measure((0.336, 0.700), (0.636, 0.700), "W1 左の縁→左の縁", at="above")
    c.bracket((0.325, 0.800), (0.370, 0.800), "W2", at="left")
    c.bracket((0.646, 0.800), (0.690, 0.800), "W2", at="right")
    c.box((0.04, 0.873), (0.235, 0.91), "W4 鋼の段の板", lead=(0.15, 0.79))
    c.save("5_west.jpg")

    # 5b. 北の翼の西面の 1 階の窓（W3）
    c = Canvas(P["PXL_20261103_043055592"], (0.30, 0.58, 0.70, 0.92))
    c.measure((0.388, 0.636), (0.556, 0.636), "W3 幅", at="above")
    c.measure((0.568, 0.645), (0.568, 0.748), "W3 高さ", at="right")
    c.measure((0.470, 0.752), (0.470, 0.876), "W3 下端の高さ（地面から）", at="right")
    c.save("5b_west_window.jpg")

    # 6. 北端の外階段
    c = Canvas(P["PXL_20261103_043123901"], (0.0, 0.10, 0.80, 0.90))
    c.note("H1：扉のある踊り場から、次の扉のある踊り場まで、段を全部数える", c.p(0.40, 0.40), lead=(0.40, 0.14))
    c.measure((0.08, 0.83), (0.53, 0.83), "S1 長さ（飛ばして可）", at="below", dash=True)
    c.note("S1 奥行き：建物の壁→階段の外側の壁", c.p(0.13, 0.66), lead=(0.20, 0.74))
    riser_inset(c, c.im.width - 345, c.im.height - 330, 1.0)
    c.save("6_north_stairs.jpg")


if __name__ == "__main__":
    sys.exit(main())
