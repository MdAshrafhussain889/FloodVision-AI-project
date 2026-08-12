from PIL import ImageFont

_font_cache: dict[int, ImageFont.ImageFont] = {}


def label_font(size: int) -> ImageFont.ImageFont:
    if size not in _font_cache:
        try:
            _font_cache[size] = ImageFont.truetype(
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size
            )
        except Exception:
            _font_cache[size] = ImageFont.load_default()
    return _font_cache[size]


def draw_detection_label(draw, bbox, label, is_victim, img_w, img_h):
    color = "#ff2020" if is_victim else "#eab308"
    border_width = 4 if is_victim else 3
    draw.rectangle(bbox, outline=color, width=border_width)
    if is_victim:
        inner = [bbox[0] + 3, bbox[1] + 3, bbox[2] - 3, bbox[3] - 3]
        if inner[2] > inner[0] and inner[3] > inner[1]:
            draw.rectangle(inner, outline="#ff8888", width=2)

    font_size = max(26, min(72, int(min(img_w, img_h) * 0.075)))
    font = label_font(font_size)
    bb = draw.textbbox((0, 0), label, font=font)
    tw = bb[2] - bb[0]
    th = bb[3] - bb[1]
    pad = max(6, font_size // 3)

    lx = max(pad, min(bbox[0], max(pad, img_w - tw - pad * 2)))
    ly = bbox[1] - th - pad * 2
    if ly < 0:
        ly = bbox[1] + pad
    if ly + th + pad * 2 > img_h:
        ly = max(pad, img_h - th - pad * 2)

    draw.rectangle([lx - pad, ly - pad, lx + tw + pad, ly + th + pad], fill=color)
    draw.text((lx, ly), label, fill="#ffffff", font=font)
