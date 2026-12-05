import io
from pathlib import Path

from PIL import Image

FIXTURES = Path(__file__).resolve().parent / "fixtures"
WIDTH, HEIGHT, FRAMES = 1280, 720, 30


def main():
    source = Image.open(FIXTURES / "sample_face.jpg").convert("RGB")
    face = source.resize((round(source.width * HEIGHT / source.height), HEIGHT), Image.LANCZOS)
    frame = Image.new("RGB", (WIDTH, HEIGHT), (36, 42, 44))
    frame.paste(face, ((WIDTH - face.width) // 2, 0))
    buffer = io.BytesIO()
    frame.save(buffer, "JPEG", quality=95, subsampling=2)
    (FIXTURES / "camera_gia_lap.mjpeg").write_bytes(buffer.getvalue() * FRAMES)
    print(FIXTURES / "camera_gia_lap.mjpeg", len(buffer.getvalue()) * FRAMES)


if __name__ == "__main__":
    main()
