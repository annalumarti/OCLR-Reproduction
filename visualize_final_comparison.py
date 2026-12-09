from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

# ============================================================
# PROJECT PATHS
# ============================================================

from project_paths import (
    DAVIS_IMAGE_ROOT,
    DAVIS_MASK_ROOT,
    RESULTS_DIR,
)

RGB = DAVIS_IMAGE_ROOT
GT = DAVIS_MASK_ROOT

VIS = RESULTS_DIR / "visualizations"

OFFICIAL = VIS / "official/DAVIS17m_m"
SYNTHETIC_3K = VIS / "synthetic300/DAVIS17m_m"
SYNTHETIC_10K = VIS / "synthetic300_10k/DAVIS17m_m"
SYNTHETIC_20K = VIS / "synthetic300_20k/DAVIS17m_m"

OUTPUT = RESULTS_DIR / "final_experiments/qualitative"
OUTPUT.mkdir(parents=True, exist_ok=True)

# ============================================================
# ACTUAL SEQUENCE-LEVEL EVALUATION RESULTS
# ============================================================

# Sequence, Official, 3K, 10K, 20K

SEQUENCES = [
    ("car-shadow",      91.23, 93.46, 93.761, 94.169),
    ("horsejump-high",  83.74, 84.32, 85.564, 86.064),
    ("mbike-trick",     65.39, 68.35, 73.568, 75.096),
    ("car-roundabout",  71.39, 71.24, 70.706, 73.560),
    ("pigs",            65.56, 21.55, 40.125, 39.437),
    ("gold-fish",       65.10, 14.16, 31.476, 33.137),
]

HEADERS = [
    "Original RGB",
    "Ground Truth",
    "Official OCLR",
    "Synthetic-300 (3K)",
    "Synthetic-300 (10K)",
    "Synthetic-300 (20K)",
]

# ============================================================
# FIGURE SETTINGS
# ============================================================

W, H = 448, 256
GAP = 12
MARGIN = 24

COLUMNS = len(HEADERS)

WIDTH = (
    COLUMNS * W
    + (COLUMNS - 1) * GAP
    + 2 * MARGIN
)

def font(size, bold=False):
    try:
        name = "arialbd.ttf" if bold else "arial.ttf"
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.load_default()


TITLE = font(34, True)
HEADER = font(24, True)
LABEL = font(24)
SMALL = font(20)


# ============================================================
# IMAGE PROCESSING
# ============================================================

def load_image(path, mask=False):

    with Image.open(path) as source:
        image = source.convert("RGB")

    method = (
        Image.Resampling.NEAREST
        if mask
        else Image.Resampling.LANCZOS
    )

    image.thumbnail((W, H), method)

    background = Image.new(
        "RGB",
        (W, H),
        "black"
    )

    background.paste(
        image,
        (
            (W - image.width) // 2,
            (H - image.height) // 2
        )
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

    rgb = {
        p.stem
        for p in (RGB / sequence).glob("*.jpg")
    }

    gt = {
        p.stem
        for p in (GT / sequence).glob("*.png")
    }

    official = {
        p.stem
        for p in (OFFICIAL / sequence).glob("*.png")
    }

    synthetic_3k = {
        p.stem
        for p in (SYNTHETIC_3K / sequence).glob("*.png")
    }

    synthetic_10k = {
        p.stem
        for p in (SYNTHETIC_10K / sequence).glob("*.png")
    }

    synthetic_20k = {
        p.stem
        for p in (SYNTHETIC_20K / sequence).glob("*.png")
    }

    frames = sorted(
        rgb
        & gt
        & official
        & synthetic_3k
        & synthetic_10k
        & synthetic_20k
    )

    return frames


def paste_row(canvas, sequence, frame, y):

    paths = [
        RGB / sequence / (frame + ".jpg"),
        GT / sequence / (frame + ".png"),
        OFFICIAL / sequence / (frame + ".png"),
        SYNTHETIC_3K / sequence / (frame + ".png"),
        SYNTHETIC_10K / sequence / (frame + ".png"),
        SYNTHETIC_20K / sequence / (frame + ".png"),
    ]

    for column, path in enumerate(paths):

        x = MARGIN + column * (W + GAP)

        canvas.paste(
            load_image(path, mask=(column != 0)),
            (x, y)
        )


def draw_headers(draw, y):

    for column, heading in enumerate(HEADERS):

        x = MARGIN + column * (W + GAP)

        centered(
            draw,
            heading,
            x,
            y,
            W,
            HEADER
        )


def score_text(scores):

    official, k3, k10, k20 = scores

    return (
        f"Sequence IoU: Official {official:.2f}%"
        f" | 3K {k3:.2f}%"
        f" | 10K {k10:.2f}%"
        f" | 20K {k20:.2f}%"
    )


# ============================================================
# VERIFY INPUT DIRECTORIES
# ============================================================

for directory in [
    RGB,
    GT,
    OFFICIAL,
    SYNTHETIC_3K,
    SYNTHETIC_10K,
    SYNTHETIC_20K
]:

    if not directory.is_dir():
        raise FileNotFoundError(directory)

print("All input directories verified.")


# ============================================================
# INDIVIDUAL SEQUENCE FIGURES
# ============================================================

overview_rows = []
skipped = []

for sequence, *scores in SEQUENCES:

    frames = common_frames(sequence)

    if len(frames) < 3:
        print("SKIP - Insufficient matching frames:", sequence)
        skipped.append(sequence)
        continue

    selected = [
        frames[int((len(frames) - 1) * fraction)]
        for fraction in (0.25, 0.50, 0.75)
    ]

    print(
        f"\n{sequence}: "
        f"{len(frames)} common frames"
    )

    print("Selected frames:", selected)

    height = 150 + 3 * (H + 45) + 30

    canvas = Image.new(
        "RGB",
        (WIDTH, height),
        "white"
    )

    draw = ImageDraw.Draw(canvas)

    centered(
        draw,
        sequence,
        0,
        18,
        WIDTH,
        TITLE
    )

    centered(
        draw,
        score_text(scores),
        0,
        65,
        WIDTH,
        LABEL
    )

    draw_headers(draw, 110)

    for row, frame in enumerate(selected):

        y = 145 + row * (H + 45)

        paste_row(
            canvas,
            sequence,
            frame,
            y
        )

        centered(
            draw,
            "Frame " + frame,
            0,
            y + H + 8,
            WIDTH,
            SMALL
        )

    destination = (
        OUTPUT / (sequence + "_final_comparison.png")
    )

    canvas.save(
        destination,
        dpi=(300, 300)
    )

    overview_rows.append(
        (sequence, selected[1], scores)
    )

    print("SAVED:", destination.name)


# ============================================================
# COMBINED QUALITATIVE OVERVIEW
# ============================================================

if overview_rows:

    height = (
        115
        + len(overview_rows) * (H + 65)
        + 30
    )

    canvas = Image.new(
        "RGB",
        (WIDTH, height),
        "white"
    )

    draw = ImageDraw.Draw(canvas)

    centered(
        draw,
        "DAVIS17-motion: Qualitative Model Comparison",
        0,
        18,
        WIDTH,
        TITLE
    )

    draw_headers(draw, 75)

    for row, item in enumerate(overview_rows):

        sequence, frame, scores = item

        y = 115 + row * (H + 65)

        centered(
            draw,
            f"{sequence} | Frame {frame} | "
            + score_text(scores),
            0,
            y,
            WIDTH,
            LABEL
        )

        paste_row(
            canvas,
            sequence,
            frame,
            y + 35
        )

    destination = (
        OUTPUT / "DAVIS_final_comparison_overview.png"
    )

    canvas.save(
        destination,
        dpi=(300, 300)
    )

    print("\nSAVED:", destination.name)


# ============================================================
# SUMMARY
# ============================================================

print()
print("=" * 65)
print("FINAL QUALITATIVE VISUALIZATION COMPLETE")
print("Sequences processed:", len(overview_rows))
print("Sequences skipped:", len(skipped))
print("Output folder:", OUTPUT)

if skipped:
    print("Missing sequences:", skipped)

print("=" * 65)