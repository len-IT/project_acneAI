import json

from PIL import Image, ImageDraw, ImageFont

from config import LESION_VI, PROCESSED, ROOT
from pipeline import AcnePipeline

OUT_DIR = ROOT / "baocao" / "images" / "ket_qua"
COLORS = {
    "blackhead": (40, 40, 40),
    "whitehead": (201, 162, 39),
    "papule": (209, 73, 91),
    "pustule": (232, 135, 30),
    "nodule": (123, 45, 139),
    "dark_spot": (122, 90, 69),
}
FONT_PATH = "C:/Windows/Fonts/arial.ttf"


def panel(image, title, draw_fn):
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    draw_fn(draw)
    header = 70
    framed = Image.new("RGB", (canvas.width, canvas.height + header), "white")
    framed.paste(canvas, (0, header))
    ImageDraw.Draw(framed).text((16, 14), title, fill=(20, 20, 20), font=ImageFont.truetype(FONT_PATH, 40))
    return framed


def legend(width):
    font = ImageFont.truetype(FONT_PATH, 30)
    strip = Image.new("RGB", (width, 70), "white")
    draw = ImageDraw.Draw(strip)
    x = 16
    for key, color in COLORS.items():
        draw.rectangle([x, 20, x + 30, 50], outline=color, width=5)
        draw.text((x + 40, 18), LESION_VI[key], fill=(20, 20, 20), font=font)
        x += 60 + int(draw.textlength(LESION_VI[key], font=font))
    return strip


def main(count=3):
    pipe = AcnePipeline()
    truth = {r["stem"]: r for r in json.loads((PROCESSED / "acne04v2_meta.json").read_text())}
    candidates = sorted(
        (r for r in truth.values() if r["split"] == "test" and r["width"] > 1000 and 15 <= len(r["boxes"]) <= 45),
        key=lambda r: r["stem"],
    )
    picks = [candidates[i] for i in (0, len(candidates) // 2, len(candidates) - 1)][:count]
    for index, record in enumerate(picks, 1):
        with Image.open(PROCESSED / "work_images" / f"{record['stem']}.jpg") as image:
            image = image.convert("RGB")
        result = pipe.run(image)
        width = max(4, image.width // 400)

        def draw_truth(draw):
            for box in record["boxes"]:
                draw.ellipse(box, outline=(30, 110, 255), width=width)

        def draw_pred(draw):
            for lesion in result["lesions"]:
                draw.rectangle(lesion["box"], outline=COLORS[lesion["type"]], width=width)

        left = panel(image, f"Nhãn chuyên gia (ACNE04-v2): {len(record['boxes'])} nốt", draw_truth)
        right = panel(image, f"Hệ thống dự đoán: {result['total_lesions']} nốt, mức {result['severity_vi']}", draw_pred)
        bottom = legend(left.width + right.width + 20)
        combined = Image.new("RGB", (left.width + right.width + 20, left.height + bottom.height), "white")
        combined.paste(left, (0, 0))
        combined.paste(right, (left.width + 20, 0))
        combined.paste(bottom, (0, left.height))
        combined.thumbnail((2400, 2400))
        path = OUT_DIR / f"ch5_vi_du_du_doan_{index}.png"
        combined.save(path)
        print("saved", path.name, record["stem"], len(record["boxes"]), result["total_lesions"])


if __name__ == "__main__":
    main()
