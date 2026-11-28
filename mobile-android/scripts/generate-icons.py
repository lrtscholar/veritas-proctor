#!/usr/bin/env python3
"""
Generates crisp anti-aliased Southern College VeritasProctor shield launcher icons
for all standard Android mipmap densities (mdpi through xxxhdpi).
"""
import os
from PIL import Image, ImageChops, ImageDraw

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "app", "src", "main", "res"))

DENSITIES = {
    "mipmap-mdpi": 48,
    "mipmap-hdpi": 72,
    "mipmap-xhdpi": 96,
    "mipmap-xxhdpi": 144,
    "mipmap-xxxhdpi": 192,
}

NAVY = (15, 35, 66, 255)           # #0F2342
NAVY_DARK = (9, 23, 44, 255)       # #09172C
BRASS = (169, 124, 40, 255)        # #A97C28
BRASS_LIGHT = (217, 190, 139, 255) # #D9BE8B
ALABASTER = (247, 245, 240, 255)   # #F7F5F0


def shield_polygon(cx, cy, w, h):
    """Build a crisp symmetrical heraldic shield polygon."""
    x0 = cx - w / 2.0
    x1 = cx + w / 2.0
    top = cy - h * 0.48
    mid = cy + h * 0.04
    bot = cy + h * 0.50
    return [
        (x0, top),
        (x1, top),
        (x1, mid),
        (cx + w * 0.42, cy + h * 0.24),
        (cx + w * 0.24, cy + h * 0.39),
        (cx, bot),
        (cx - w * 0.24, cy + h * 0.39),
        (cx - w * 0.42, cy + h * 0.24),
        (x0, mid),
    ]


def composite_clipped(base, overlay_rgba, mask_l):
    """Alpha-composite overlay onto base strictly inside mask_l."""
    r, g, b, a = overlay_rgba.split()
    clipped_a = ImageChops.multiply(a, mask_l)
    clipped = Image.merge("RGBA", (r, g, b, clipped_a))
    return Image.alpha_composite(base, clipped)


def render_icon(size, is_round=False):
    scale = 4
    s = size * scale
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Background badge (rounded square or circle)
    margin = int(s * 0.04)
    bg_mask = Image.new("L", (s, s), 0)
    if is_round:
        draw.ellipse([margin, margin, s - margin, s - margin], fill=NAVY)
        ImageDraw.Draw(bg_mask).ellipse([margin, margin, s - margin, s - margin], fill=255)
    else:
        radius = int(s * 0.20)
        draw.rounded_rectangle([margin, margin, s - margin, s - margin], radius=radius, fill=NAVY)
        ImageDraw.Draw(bg_mask).rounded_rectangle(
            [margin, margin, s - margin, s - margin], radius=radius, fill=255
        )

    # Lower-half subtle navy shading
    bg_shade = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    ImageDraw.Draw(bg_shade).rectangle([0, s // 2, s, s], fill=NAVY_DARK)
    img = composite_clipped(img, bg_shade, bg_mask)

    cx, cy = s * 0.5, s * 0.51

    # Outer burnished brass shield
    outer_pts = shield_polygon(cx, cy, s * 0.66, s * 0.72)
    outer_layer = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    ImageDraw.Draw(outer_layer).polygon(outer_pts, fill=BRASS)
    img = Image.alpha_composite(img, outer_layer)

    # Upper brass highlight clipped to outer shield
    shield_mask = Image.new("L", (s, s), 0)
    ImageDraw.Draw(shield_mask).polygon(outer_pts, fill=255)
    top_highlight = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    ImageDraw.Draw(top_highlight).rectangle([0, 0, s, int(cy)], fill=BRASS_LIGHT)
    img = composite_clipped(img, top_highlight, shield_mask)

    # Inner Southern Navy shield
    inner_pts = shield_polygon(cx, cy, s * 0.54, s * 0.60)
    inner_layer = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    ImageDraw.Draw(inner_layer).polygon(inner_pts, fill=NAVY)
    img = Image.alpha_composite(img, inner_layer)

    # Lower-half inner navy shading
    inner_mask = Image.new("L", (s, s), 0)
    ImageDraw.Draw(inner_mask).polygon(inner_pts, fill=255)
    inner_shade = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    ImageDraw.Draw(inner_shade).rectangle([0, int(cy + s * 0.02), s, s], fill=NAVY_DARK)
    img = composite_clipped(img, inner_shade, inner_mask)

    # Warm Alabaster Veritas 'V'
    v_pts = [
        (cx - s * 0.195, cy - s * 0.16),
        (cx - s * 0.085, cy - s * 0.16),
        (cx, cy + s * 0.075),
        (cx + s * 0.085, cy - s * 0.16),
        (cx + s * 0.195, cy - s * 0.16),
        (cx + s * 0.052, cy + s * 0.195),
        (cx - s * 0.052, cy + s * 0.195),
    ]
    v_layer = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    ImageDraw.Draw(v_layer).polygon(v_pts, fill=ALABASTER)
    img = Image.alpha_composite(img, v_layer)

    return img.resize((size, size), Image.Resampling.LANCZOS)


def main():
    for folder, size in DENSITIES.items():
        out_dir = os.path.join(RES_DIR, folder)
        os.makedirs(out_dir, exist_ok=True)
        render_icon(size, is_round=False).save(os.path.join(out_dir, "ic_launcher.png"), "PNG")
        render_icon(size, is_round=True).save(os.path.join(out_dir, "ic_launcher_round.png"), "PNG")
        print(f"Generated {folder} icons ({size}x{size})")


if __name__ == "__main__":
    main()
