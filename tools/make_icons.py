"""Draw the HowsItGo? app icons: a tonal field (12 tones on the circle of fifths) inside radio rings."""
import math
import os

from PIL import Image, ImageDraw, ImageFilter

OUT = os.path.join(os.path.dirname(__file__), "..", "static", "icons")


def icon(size: int, pad: float = 0.0) -> Image.Image:
    S = size * 4  # supersample
    img = Image.new("RGB", (S, S), (7, 10, 18))
    # deep-space radial glow
    glow = Image.new("RGB", (S, S), (0, 0, 0))
    g = ImageDraw.Draw(glow)
    for r in range(int(S * 0.62), 0, -8):
        t = r / (S * 0.62)
        g.ellipse([S / 2 - r, S / 2 - r, S / 2 + r, S / 2 + r],
                  fill=(int(14 + 30 * (1 - t)), int(18 + 22 * (1 - t)), int(40 + 40 * (1 - t))))
    img = Image.blend(img, glow, 0.9)
    d = ImageDraw.Draw(img)
    cx = cy = S / 2
    scale = 1 - pad
    # radio rings
    for i, rr in enumerate((0.42, 0.33, 0.24)):
        r = S * rr * scale
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(255, 181, 71, 255) if i == 0 else (90, 104, 150),
                  width=max(2, int(S * (0.012 if i == 0 else 0.007))))
    # 12 tones
    R = S * 0.33 * scale
    for k in range(12):
        a = -math.pi / 2 + k * math.pi / 6
        x, y = cx + R * math.cos(a), cy + R * math.sin(a)
        hue = k / 12
        col = tuple(int(c) for c in _hsv(hue, 0.55, 1.0))
        rad = S * (0.045 if k == 8 else 0.028) * scale
        d.ellipse([x - rad, y - rad, x + rad, y + rad], fill=col)
    # glowing "now" signal in the middle
    halo = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    h = ImageDraw.Draw(halo)
    r = S * 0.11 * scale
    h.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(255, 181, 71, 200))
    halo = halo.filter(ImageFilter.GaussianBlur(S * 0.04))
    img.paste(halo, (0, 0), halo)
    r = S * 0.05 * scale
    d = ImageDraw.Draw(img)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(255, 226, 170))
    return img.resize((size, size), Image.LANCZOS)


def _hsv(h, s, v):
    import colorsys
    return [255 * c for c in colorsys.hsv_to_rgb(h, s, v)]


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for size in (180, 192, 512):
        icon(size).save(os.path.join(OUT, f"icon-{size}.png"))
    icon(512, pad=0.18).save(os.path.join(OUT, "icon-maskable-512.png"))
    print("icons written to", os.path.abspath(OUT))
