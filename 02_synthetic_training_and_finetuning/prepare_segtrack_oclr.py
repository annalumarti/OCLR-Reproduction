from pathlib import Path
import shutil

import cv2
import numpy as np


# ============================================================
# Paths
# ============================================================

from project_paths import PROJECT_DIR, DATA_ROOT, RAFT_CHECKPOINT

SOURCE_ROOT = (
    DATA_ROOT
    / "SegTrackv2"
)

OUTPUT_ROOT = (
    DATA_ROOT
    / "SegTrackv2_OCLR"
)

SOURCE_IMAGES = (
    SOURCE_ROOT
    / "JPEGImages"
)

SOURCE_GT = (
    SOURCE_ROOT
    / "GroundTruth"
)

OUTPUT_IMAGES = (
    OUTPUT_ROOT
    / "JPEGImages"
)

OUTPUT_ANNOTATIONS = (
    OUTPUT_ROOT
    / "Annotations"
)


# ============================================================
# Same 14 sequences used by OCLR config.py
# ============================================================

SEQUENCES = [
    "drift",
    "birdfall",
    "girl",
    "cheetah",
    "worm",
    "parachute",
    "monkeydog",
    "hummingbird",
    "soldier",
    "bmx",
    "frog",
    "penguin",
    "monkey",
    "bird_of_paradise",
]


SUPPORTED_IMAGE_EXTENSIONS = {
    ".png",
    ".bmp",
    ".jpg",
    ".jpeg",
}


# ============================================================
# Helpers
# ============================================================

def list_images(folder):
    files = [
        path
        for path in folder.iterdir()
        if (
            path.is_file()
            and path.suffix.lower()
            in SUPPORTED_IMAGE_EXTENSIONS
        )
    ]

    return sorted(
        files,
        key=lambda p: p.name,
    )


def read_frame(path):
    image = cv2.imread(
        str(path),
        cv2.IMREAD_COLOR,
    )

    if image is None:
        raise RuntimeError(
            f"Could not read image: {path}"
        )

    return image


def read_binary_mask(path):
    mask = cv2.imread(
        str(path),
        cv2.IMREAD_GRAYSCALE,
    )

    if mask is None:
        raise RuntimeError(
            f"Could not read mask: {path}"
        )

    # Convert any non-zero foreground
    # value into a clean binary mask.
    mask = (
        mask > 0
    ).astype(np.uint8) * 255

    return mask


# ============================================================
# Prepare clean output folder
# ============================================================

print("=" * 72)
print("PREPARING SEGTRACK v2 FOR OCLR")
print("=" * 72)

print(f"Source: {SOURCE_ROOT}")
print(f"Output: {OUTPUT_ROOT}")

if not SOURCE_IMAGES.is_dir():
    raise FileNotFoundError(
        f"Missing source images: {SOURCE_IMAGES}"
    )

if not SOURCE_GT.is_dir():
    raise FileNotFoundError(
        f"Missing ground truth: {SOURCE_GT}"
    )

# This removes ONLY our generated OCLR copy.
# The original SegTrackv2 folder is untouched.
if OUTPUT_ROOT.exists():
    print(
        "\nRemoving previous generated "
        "SegTrackv2_OCLR folder..."
    )

    shutil.rmtree(
        OUTPUT_ROOT
    )

OUTPUT_IMAGES.mkdir(
    parents=True,
    exist_ok=True,
)

OUTPUT_ANNOTATIONS.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# Convert each sequence
# ============================================================

total_frames = 0
total_masks = 0

for sequence in SEQUENCES:

    print("")
    print("-" * 72)
    print(f"Sequence: {sequence}")

    source_image_dir = (
        SOURCE_IMAGES
        / sequence
    )

    source_gt_dir = (
        SOURCE_GT
        / sequence
    )

    output_image_dir = (
        OUTPUT_IMAGES
        / sequence
    )

    output_gt_dir = (
        OUTPUT_ANNOTATIONS
        / sequence
    )

    if not source_image_dir.is_dir():
        raise FileNotFoundError(
            f"Missing image folder: "
            f"{source_image_dir}"
        )

    if not source_gt_dir.is_dir():
        raise FileNotFoundError(
            f"Missing GT folder: "
            f"{source_gt_dir}"
        )

    output_image_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_gt_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # RGB frames
    #
    # Raw SegTrack mixes PNG and BMP.
    # Convert all of them to sequential JPG:
    #
    #   00000.jpg
    #   00001.jpg
    #   ...
    # --------------------------------------------------------

    source_frames = list_images(
        source_image_dir
    )

    if len(source_frames) == 0:
        raise RuntimeError(
            f"No frames found for {sequence}"
        )

    for index, frame_path in enumerate(
        source_frames
    ):
        image = read_frame(
            frame_path
        )

        output_path = (
            output_image_dir
            / f"{index:05d}.jpg"
        )

        success = cv2.imwrite(
            str(output_path),
            image,
        )

        if not success:
            raise RuntimeError(
                f"Failed writing: {output_path}"
            )

    print(
        f"RGB frames converted: "
        f"{len(source_frames)}"
    )

    # --------------------------------------------------------
    # Determine GT structure.
    #
    # Single-object sequences:
    #   GroundTruth/sequence/*.png
    #
    # Multi-object sequences:
    #   GroundTruth/sequence/1/*
    #   GroundTruth/sequence/2/*
    #   ...
    #
    # OCLR evaluates SegTrack as binary foreground,
    # so multiple object masks are unioned.
    # --------------------------------------------------------

    object_dirs = sorted(
        [
            path
            for path
            in source_gt_dir.iterdir()
            if path.is_dir()
        ],
        key=lambda p: p.name,
    )

    # --------------------------------------------------------
    # MULTI-OBJECT
    # --------------------------------------------------------

    if object_dirs:

        print(
            f"Multi-object GT: "
            f"{len(object_dirs)} objects"
        )

        object_mask_lists = []

        for object_dir in object_dirs:

            masks = list_images(
                object_dir
            )

            if len(masks) == 0:
                raise RuntimeError(
                    f"No masks in "
                    f"{object_dir}"
                )

            object_mask_lists.append(
                masks
            )

            print(
                f"  object "
                f"{object_dir.name}: "
                f"{len(masks)} masks"
            )

        mask_counts = [
            len(mask_list)
            for mask_list
            in object_mask_lists
        ]

        if len(set(mask_counts)) != 1:
            raise RuntimeError(
                f"{sequence}: object mask "
                f"counts differ: "
                f"{mask_counts}"
            )

        annotation_count = (
            mask_counts[0]
        )

        if (
            annotation_count
            != len(source_frames)
        ):
            raise RuntimeError(
                f"{sequence}: "
                f"{len(source_frames)} RGB "
                f"frames but "
                f"{annotation_count} GT frames"
            )

        for index in range(
            annotation_count
        ):

            combined = None

            for mask_list in (
                object_mask_lists
            ):
                mask = read_binary_mask(
                    mask_list[index]
                )

                if combined is None:
                    combined = mask.copy()

                else:
                    if (
                        combined.shape
                        != mask.shape
                    ):
                        raise RuntimeError(
                            f"{sequence} frame "
                            f"{index}: mask "
                            f"shape mismatch"
                        )

                    combined = np.maximum(
                        combined,
                        mask,
                    )

            output_path = (
                output_gt_dir
                / f"{index:05d}.png"
            )

            success = cv2.imwrite(
                str(output_path),
                combined,
            )

            if not success:
                raise RuntimeError(
                    f"Failed writing: "
                    f"{output_path}"
                )

    # --------------------------------------------------------
    # SINGLE-OBJECT
    # --------------------------------------------------------

    else:

        source_masks = list_images(
            source_gt_dir
        )

        # MotionGrouping's SegTrack preprocessing
        # removes this extra Worm mask before
        # sequential renaming.
        if sequence == "worm":

            source_masks = [
                mask
                for mask
                in source_masks
                if (
                    mask.name
                    != "0000000000.png"
                )
            ]

        annotation_count = len(
            source_masks
        )

        print(
            f"Single-object GT: "
            f"{annotation_count} masks"
        )

        if (
            annotation_count
            != len(source_frames)
        ):
            raise RuntimeError(
                f"{sequence}: "
                f"{len(source_frames)} RGB "
                f"frames but "
                f"{annotation_count} GT masks"
            )

        for index, mask_path in enumerate(
            source_masks
        ):

            mask = read_binary_mask(
                mask_path
            )

            output_path = (
                output_gt_dir
                / f"{index:05d}.png"
            )

            success = cv2.imwrite(
                str(output_path),
                mask,
            )

            if not success:
                raise RuntimeError(
                    f"Failed writing: "
                    f"{output_path}"
                )

    # --------------------------------------------------------
    # Verify prepared sequence
    # --------------------------------------------------------

    generated_frames = len(
        list(
            output_image_dir.glob(
                "*.jpg"
            )
        )
    )

    generated_masks = len(
        list(
            output_gt_dir.glob(
                "*.png"
            )
        )
    )

    if (
        generated_frames
        != generated_masks
    ):
        raise RuntimeError(
            f"{sequence}: prepared count "
            f"mismatch RGB="
            f"{generated_frames}, "
            f"GT={generated_masks}"
        )

    print(
        f"Prepared: "
        f"{generated_frames} RGB + "
        f"{generated_masks} masks"
    )

    total_frames += (
        generated_frames
    )

    total_masks += (
        generated_masks
    )


# ============================================================
# Final verification
# ============================================================

print("")
print("=" * 72)
print("FINAL VERIFICATION")
print("=" * 72)

prepared_sequences = sorted(
    [
        folder.name
        for folder
        in OUTPUT_IMAGES.iterdir()
        if folder.is_dir()
    ]
)

if set(prepared_sequences) != set(
    SEQUENCES
):
    raise RuntimeError(
        "Prepared sequence list does "
        "not match expected OCLR list."
    )

print(
    f"Sequences prepared: "
    f"{len(prepared_sequences)}/"
    f"{len(SEQUENCES)}"
)

print(
    f"Total RGB frames: "
    f"{total_frames}"
)

print(
    f"Total annotation masks: "
    f"{total_masks}"
)

print(
    "\nSEGTRACK v2 OCLR "
    "PREPROCESSING COMPLETE"
)

print(
    f"\nPrepared dataset:\n"
    f"{OUTPUT_ROOT}"
)

print("=" * 72)