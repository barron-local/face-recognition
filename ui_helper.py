import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os

def put_thai_text(img, text, position, font_size=20, color=(0, 255, 0), font_path=None):
    """
    Draw text with Unicode/Thai language support on an OpenCV BGR image using PIL.
    """
    if font_path is None or not os.path.exists(font_path):
        # Look for default Windows fonts that support Thai
        thai_fonts = [
            "C:/Windows/Fonts/tahoma.ttf",
            "C:/Windows/Fonts/leelawad.ttf",
            "C:/Windows/Fonts/arial.ttf"
        ]
        for f in thai_fonts:
            if os.path.exists(f):
                font_path = f
                break

    try:
        font = ImageFont.truetype(font_path, font_size) if font_path else ImageFont.load_default()
    except Exception:
        font = ImageFont.load_default()

    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    draw.text(position, text, font=font, fill=(color[2], color[1], color[0])) # Convert BGR to RGB
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

def draw_person_card(img, bbox, name, details, sim_score=None):
    """
    Draw a clean, modern HUD card showing face bounding box and full profile.
    """
    x1, y1, x2, y2 = [int(v) for v in bbox]
    h, w, _ = img.shape
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    is_known = name != "Unknown"
    box_color = (46, 204, 113) if is_known else (70, 70, 220) # Green for known, Red for unknown

    # Draw face box with corner accents
    cv2.rectangle(img, (x1, y1), (x2, y2), box_color, 2)
    corner_len = min(20, (x2 - x1) // 4, (y2 - y1) // 4)
    # Corners
    cv2.line(img, (x1, y1), (x1 + corner_len, y1), box_color, 4)
    cv2.line(img, (x1, y1), (x1, y1 + corner_len), box_color, 4)
    cv2.line(img, (x2, y1), (x2 - corner_len, y1), box_color, 4)
    cv2.line(img, (x2, y1), (x2, y1 + corner_len), box_color, 4)
    cv2.line(img, (x1, y2), (x1 + corner_len, y2), box_color, 4)
    cv2.line(img, (x1, y2), (x1, y2 - corner_len), box_color, 4)
    cv2.line(img, (x2, y2), (x2 - corner_len, y2), box_color, 4)
    cv2.line(img, (x2, y2), (x2, y2 - corner_len), box_color, 4)

    # Prepare info card text
    lines = []
    if is_known:
        score_text = f" ({sim_score*100:.1f}%)" if sim_score is not None else ""
        lines.append(f"ชื่อ: {name}{score_text}")
        for k, v in details.items():
            lines.append(f"{k}: {v}")
    else:
        lines.append("บุคคลไม่ทราบชื่อ (Unknown)")
        lines.append("ไม่มีประวัติในระบบ")

    # Position info card
    card_x = x2 + 10
    card_y = y1
    if card_x + 280 > w:
        card_x = max(10, x1 - 290)

    card_w = 280
    line_height = 28
    card_h = len(lines) * line_height + 20

    # Draw semi-transparent card background
    overlay = img.copy()
    cv2.rectangle(overlay, (card_x, card_y), (card_x + card_w, card_y + card_h), (25, 25, 25), -1)
    cv2.rectangle(overlay, (card_x, card_y), (card_x + card_w, card_y + card_h), box_color, 1)
    cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)

    # Render lines onto img
    for i, line in enumerate(lines):
        text_y = card_y + 10 + i * line_height
        text_color = (255, 255, 255) if i > 0 else ((100, 255, 100) if is_known else (150, 150, 255))
        img = put_thai_text(img, line, (card_x + 10, text_y), font_size=18, color=text_color)

    return img
