import os
import random
import shutil
from pathlib import Path
import cv2


def extract_stratified_frames(
    input_folder,
    output_folder,
    num_frames=25,
    max_total_frames=250,
    seed=42,
):
    """
    Extracts up to `num_frames` stratified random frames per video into `output_folder`,
    stopping once `max_total_frames` is reached (if set).
    """
    rng = random.Random(seed)
    input_path = Path(input_folder)
    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)

    video_extensions = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".m4v"}
    video_files = sorted(
        f for f in input_path.iterdir() if f.is_file() and f.suffix.lower() in video_extensions
    )

    if not video_files:
        print(f"No video files found in '{input_folder}'.")
        return []

    print(
        f"Found {len(video_files)} video(s). Extracting up to {num_frames} frames each "
        f"(cap={max_total_frames}, seed={seed})..."
    )

    saved_files = []
    for video_file in video_files:
        if max_total_frames is not None and len(saved_files) >= max_total_frames:
            print(f"Reached max_total_frames ({max_total_frames}). Stopping extraction.")
            break

        cap = cv2.VideoCapture(str(video_file))
        if not cap.isOpened():
            print(f"Warning: Could not open video {video_file.name}")
            continue

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            print(f"Warning: Could not determine frame count for {video_file.name}")
            cap.release()
            continue

        remaining_budget = (
            max_total_frames - len(saved_files) if max_total_frames is not None else num_frames
        )
        target_for_video = min(num_frames, remaining_budget)

        if total_frames <= target_for_video:
            selected_indices = list(range(total_frames))
        else:
            bin_size = total_frames / target_for_video
            selected_indices = []
            for i in range(target_for_video):
                start = int(i * bin_size)
                end = int((i + 1) * bin_size) if i < target_for_video - 1 else total_frames
                selected_indices.append(rng.randint(start, max(start, end - 1)))

        video_stem = video_file.stem
        extracted_count = 0

        for frame_idx in selected_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if ret:
                out_filename = f"{video_stem}_frame_{frame_idx:06d}.jpg"
                out_filepath = output_path / out_filename
                cv2.imwrite(str(out_filepath), frame)
                saved_files.append(out_filepath)
                extracted_count += 1
            else:
                print(f"Failed to read frame {frame_idx} from {video_file.name}")

        cap.release()
        print(f"-> Extracted {extracted_count} frames from {video_file.name}")

    print(f"\nSaved {len(saved_files)} total frames to '{output_folder}/'")
    return saved_files


def seeded_random_split(
    source_folder,
    splits_folder,
    train_ratio=0.70,
    val_ratio=0.15,
    test_ratio=0.15,
    seed=42,
    move_files=False,
):
    """
    Randomly splits top-level images in `source_folder` into train / val / test
    inside `splits_folder` using `seed`.
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    rng = random.Random(seed)
    source_path = Path(source_folder)
    splits_path = Path(splits_folder)

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = sorted(
        f for f in source_path.iterdir() if f.is_file() and f.suffix.lower() in image_extensions
    )

    if not images:
        print(f"No top-level images found in '{source_folder}' to split.")
        return

    rng.shuffle(images)

    n_total = len(images)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    split_map = {
        "train": images[:n_train],
        "val": images[n_train : n_train + n_val],
        "test": images[n_train + n_val :],
    }

    transfer_fn = shutil.move if move_files else shutil.copy2

    for split_name, split_files in split_map.items():
        target_dir = splits_path / split_name
        target_dir.mkdir(parents=True, exist_ok=True)
        for img_path in split_files:
            transfer_fn(str(img_path), str(target_dir / img_path.name))
        print(f"-> {split_name}: {len(split_files)} images -> '{target_dir}/'")


if __name__ == "__main__":
    SEED = 23
    NUM_FRAMES_PER_VIDEO = 25
    MAX_TOTAL_FRAMES = 250

    RAW_VIDEOS_DIR = "./raw_videos"
    UNANNOTATED_DIR = "./unannotated_frames"

    os.makedirs(RAW_VIDEOS_DIR, exist_ok=True)
    os.makedirs(UNANNOTATED_DIR, exist_ok=True)

    # 1. Extract up to 25 stratified random frames per video (capped at 250 total)
    extract_stratified_frames(
        input_folder=RAW_VIDEOS_DIR,
        output_folder=UNANNOTATED_DIR,
        num_frames=NUM_FRAMES_PER_VIDEO,
        max_total_frames=MAX_TOTAL_FRAMES,
        seed=SEED,
    )

    # 2. Split 70% train / 15% val / 15% test inside ./unannotated_frames
    seeded_random_split(
        source_folder=UNANNOTATED_DIR,
        splits_folder=UNANNOTATED_DIR,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=SEED,
        move_files=True, 
    )