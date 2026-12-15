"""Paper Fig.4 families applied to test RGB crops before GenD preprocessing."""
import io
import math
from PIL import Image, ImageFilter


def validate_degradation(kind, severity):
    if kind not in ("none", "blur", "jpeg", "resize"):
        raise ValueError("Unknown test degradation")
    if kind == "none":
        if severity is not None:
            raise ValueError("No severity is used for clean images")
        return
    if severity is None or not math.isfinite(float(severity)):
        raise ValueError("A finite degradation severity is required")
    if kind == "blur" and severity <= 0:
        raise ValueError("Blur severity is a positive Gaussian radius in pixels")
    if kind == "jpeg" and (not 1 <= severity <= 100 or int(severity) != severity):
        raise ValueError("JPEG quality must be an integer in [1,100]")
    if kind == "resize" and not 0 < severity <= 1:
        raise ValueError("Resize factor must be in (0,1]")


def degrade_image(image, kind="none", severity=None):
    validate_degradation(kind, severity)
    if kind == "none":
        return image
    if kind == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=float(severity)))
    if kind == "resize":
        size = tuple(max(1, int(round(v * severity))) for v in image.size)
        return image.resize(size, Image.BILINEAR)
    stream = io.BytesIO()
    image.save(stream, format="JPEG", quality=int(severity))
    stream.seek(0)
    with Image.open(stream) as compressed:
        return compressed.convert("RGB").copy()
