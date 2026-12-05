import csv
import shutil
from pathlib import Path
import cv2

PROJECT = Path(__file__).resolve().parents[2]
SOURCE = PROJECT / "data/metadata/uadfv_video_split.csv"
OUTPUT = PROJECT / "data/processed/uadfv_frames"
MANIFEST = PROJECT / "data/metadata/uadfv_frames.csv"

FRAMES_PER_VIDEO = 8
JPEG_QUALITY = 90

if not SOURCE.exists():
    raise FileNotFoundError(SOURCE)

if OUTPUT.exists() and any(OUTPUT.iterdir()):
    raise FileExistsError(
        f"Output directory is not empty: {OUTPUT}"
    )

if MANIFEST.exists():
    raise FileExistsError(
        f"Manifest already exists: {MANIFEST}"
    )

with SOURCE.open(encoding="utf-8", newline="") as f:
    videos = list(csv.DictReader(f))

if len(videos) != 98:
    raise ValueError(f"Expected 98 videos, found {len(videos)}")

staging = OUTPUT.with_name(OUTPUT.name + "_staging")

if staging.exists():
    raise FileExistsError(f"Staging directory exists: {staging}")

staging.mkdir(parents=True)

records = []
failures = []

try:
    for index, video in enumerate(videos, start=1):
        video_path = PROJECT / video["video_path"]
        pair_id = video["pair_id"]
        label = video["label"]
        split = video["split"]

        if not video_path.exists():
            failures.append(f"Missing video: {video_path}")
            continue

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            failures.append(f"Cannot open: {video_path}")
            continue

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        if frame_count <= 0 or fps <= 0:
            failures.append(f"Invalid video metadata: {video_path}")
            cap.release()
            continue

        duration = frame_count / fps
        output_dir = staging / split / label
        output_dir.mkdir(parents=True, exist_ok=True)

        successful = 0

        for frame_index in range(FRAMES_PER_VIDEO):
            fraction = (frame_index + 1) / (FRAMES_PER_VIDEO + 1)
            timestamp = duration * fraction

            cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
            ok, frame = cap.read()

            if not ok or frame is None:
                failures.append(
                    f"Frame read failed: {video_path}, "
                    f"sample {frame_index + 1}"
                )
                continue

            filename = f"{pair_id}_{frame_index + 1:02d}.jpg"
            destination = output_dir / filename

            written = cv2.imwrite(
                str(destination),
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
            )

            if not written:
                failures.append(f"Could not save: {destination}")
                continue

            records.append({
                "frame_path": destination.relative_to(PROJECT).as_posix(),
                "video_path": video["video_path"],
                "pair_id": pair_id,
                "label": label,
                "split": split,
                "frame_number": frame_index + 1,
                "timestamp_seconds": round(timestamp, 3)
            })
            successful += 1

        cap.release()

        if successful != FRAMES_PER_VIDEO:
            failures.append(
                f"{video_path}: extracted {successful}/"
                f"{FRAMES_PER_VIDEO} frames"
            )

        print(f"[{index}/98] {video_path.name}: {successful}/8 frames")

    if failures:
        raise RuntimeError(
            "Extraction encountered errors:\n" + "\n".join(failures)
        )

    if len(records) != 98 * FRAMES_PER_VIDEO:
        raise RuntimeError(
            f"Expected 784 frames, got {len(records)}"
        )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    staging.rename(OUTPUT)

    with MANIFEST.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "frame_path", "video_path", "pair_id",
                "label", "split", "frame_number",
                "timestamp_seconds"
            ]
        )
        writer.writeheader()
        writer.writerows(records)

    print("\nFRAME EXTRACTION COMPLETE")
    print("Total frames:", len(records))
    print("Frame directory:", OUTPUT)
    print("Frame manifest:", MANIFEST)

    for split in ("train", "val", "test"):
        selected = [r for r in records if r["split"] == split]
        print(f"{split.upper()}: {len(selected)} frames")

except Exception:
    if staging.exists():
        shutil.rmtree(staging)
    raise
