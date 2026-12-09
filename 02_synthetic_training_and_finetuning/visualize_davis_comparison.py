from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

from project_paths import DAVIS_IMAGE_ROOT, DAVIS_MASK_ROOT, RESULTS_DIR

RGB = DAVIS_IMAGE_ROOT
GT = DAVIS_MASK_ROOT
OFFICIAL = RESULTS_DIR / 'visualizations/official/DAVIS17m_m'
SYNTHETIC = RESULTS_DIR / 'visualizations/synthetic300/DAVIS17m_m'
OUTPUT = RESULTS_DIR / 'visualizations/comparison_figures'
OUTPUT.mkdir(parents=True, exist_ok=True)

# Sequence-level IoU from actual evaluations
SEQUENCES = [
    ("car-shadow", 91.23, 93.46),
    ("horsejump-high", 83.74, 84.32),
    ("mbike-trick", 65.39, 68.35),
    ("car-roundabout", 71.39, 71.24),
    ("pigs", 65.56, 21.55),
    ("gold-fish", 65.10, 14.16),
]

HEADERS = [
    "Original RGB",
    "Ground Truth",
    "Official OCLR",
    "Synthetic-300",
]

W, H = 448, 256
GAP = 12
MARGIN = 24
WIDTH = 4 * W + 3 * GAP + 2 * MARGIN

def font(size, bold=False):
    try:
        name = "arialbd.ttf" if bold else "arial.ttf"
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.load_default()

TITLE = font(28, True)
HEADER = font(22, True)
LABEL = font(18)
SMALL = font(16)

def load_image(path, mask=False):
    with Image.open(path) as source:
        image = source.convert("RGB")

    method = (
        Image.Resampling.NEAREST
        if mask else Image.Resampling.LANCZOS
    )

    image.thumbnail((W, H), method)

    background = Image.new("RGB", (W, H), "black")
    background.paste(
        image,
        ((W - image.width) // 2,
         (H - image.height) // 2)
    )
    return background

def centered(draw, text, x, y, width, text_font):
    draw.text(
        (x + width / 2, y),
        text,
        font=text_font,
        fill="#172033",
        anchor="mt"
    )

def common_frames(sequence):
    rgb = {p.stem for p in (RGB / sequence).glob("*.jpg")}
    gt = {p.stem for p in (GT / sequence).glob("*.png")}
    official = {
        p.stem for p in (OFFICIAL / sequence).glob("*.png")
    }
    synthetic = {
        p.stem for p in (SYNTHETIC / sequence).glob("*.png")
    }

    return sorted(rgb & gt & official & synthetic)

def paste_row(canvas, sequence, frame, y):
    paths = [
        RGB / sequence / (frame + ".jpg"),
        GT / sequence / (frame + ".png"),
        OFFICIAL / sequence / (frame + ".png"),
        SYNTHETIC / sequence / (frame + ".png"),
    ]

    for column, path in enumerate(paths):
        x = MARGIN + column * (W + GAP)
        canvas.paste(load_image(path, column != 0), (x, y))

def draw_headers(draw, y):
    for column, heading in enumerate(HEADERS):
        x = MARGIN + column * (W + GAP)
        centered(draw, heading, x, y, W, HEADER)

# Generate individual sequence figures
overview_rows = []

for sequence, official_iou, synthetic_iou in SEQUENCES:

    frames = common_frames(sequence)

    if not frames:
        print("SKIP - Missing matching files:", sequence)
        continue

    selected = [
        frames[int((len(frames) - 1) * fraction)]
        for fraction in (0.25, 0.50, 0.75)
    ]

    height = 130 + 3 * (H + 40) + 30

    canvas = Image.new("RGB", (WIDTH, height), "white")
    draw = ImageDraw.Draw(canvas)

    centered(
        draw, sequence, 0, 18, WIDTH, TITLE
    )

    centered(
        draw,
        f"Sequence IoU: Official {official_iou:.2f}%"
        f" | Synthetic-300 {synthetic_iou:.2f}%",
        0, 55, WIDTH, LABEL
    )

    draw_headers(draw, 94)

    for row, frame in enumerate(selected):
        y = 125 + row * (H + 40)

        paste_row(canvas, sequence, frame, y)

        centered(
            draw, "Frame " + frame,
            0, y + H + 8, WIDTH, SMALL
        )

    destination = OUTPUT / (sequence + "_comparison.png")

    canvas.save(destination, dpi=(300, 300))

    overview_rows.append(
        (sequence, selected[1], official_iou, synthetic_iou)
    )

    print("SAVED:", destination.name)

# Generate combined overview
if overview_rows:

    height = 115 + len(overview_rows) * (H + 55) + 30

    canvas = Image.new("RGB", (WIDTH, height), "white")
    draw = ImageDraw.Draw(canvas)

    centered(
        draw,
        "DAVIS17-motion: Qualitative Comparison",
        0, 18, WIDTH, TITLE
    )

    draw_headers(draw, 70)

    for row, item in enumerate(overview_rows):

        sequence, frame, official_iou, synthetic_iou = item

        y = 105 + row * (H + 55)

        centered(
            draw,
            f"{sequence} | Frame {frame} | "
            f"Official: {official_iou:.2f}% | "
            f"Synthetic-300: {synthetic_iou:.2f}%",
            0, y, WIDTH, LABEL
        )

        paste_row(canvas, sequence, frame, y + 30)

    destination = OUTPUT / "DAVIS_comparison_overview.png"
    canvas.save(destination, dpi=(300, 300))

    print("SAVED:", destination.name)

print()
print("=" * 60)
print("VISUALIZATION GENERATION COMPLETE")
print("Output folder:", OUTPUT)
print("=" * 60)
