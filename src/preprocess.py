import cv2
import numpy as np

IMG_SIZE = 224

def read_image(path):
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError("Unable to read image.")
    return img

def crop_retina(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return img

    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)

    pad = int(0.03 * max(w, h))
    x1, y1 = max(0, x - pad), max(0, y - pad)
    x2, y2 = min(img.shape[1], x + w + pad), min(img.shape[0], y + h + pad)
    cropped = img[y1:y2, x1:x2]

    return cropped if cropped.size else img

def clahe_enhance(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    enhanced = cv2.merge((l, a, b))
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

def preprocess_bgr(img, size=IMG_SIZE):
    cropped = crop_retina(img)
    enhanced = clahe_enhance(cropped)
    filtered = cv2.GaussianBlur(enhanced, (3, 3), 0)
    resized = cv2.resize(filtered, (size, size))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return rgb

def quality_check(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (512, 512))

    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_brightness = float(gray.mean())
    dark_ratio = float((gray < 15).mean())
    bright_ratio = float((gray > 245).mean())

    reasons = []

    # These are conservative prototype thresholds and must be calibrated
    # against the actual camp camera/dataset before field deployment.
    if blur_score < 35:
        reasons.append("image may be too blurry")
    if mean_brightness < 35:
        reasons.append("image may be too dark")
    if mean_brightness > 225:
        reasons.append("image may be overexposed")
    if dark_ratio > 0.65:
        reasons.append("large dark area detected")
    if bright_ratio > 0.35:
        reasons.append("large bright/glare area detected")

    usable = len(reasons) == 0

    return {
        "usable": usable,
        "blur_score": round(blur_score, 2),
        "mean_brightness": round(mean_brightness, 2),
        "dark_ratio": round(dark_ratio, 3),
        "bright_ratio": round(bright_ratio, 3),
        "reasons": reasons
    }
