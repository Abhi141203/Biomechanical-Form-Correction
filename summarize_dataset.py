
from pathlib import Path
from collections import Counter
import csv
import re

DATASET_PATH = Path("dataset")

video_files = list(DATASET_PATH.rglob("*.mp4"))

exercise_counts = Counter()
quality_counts = Counter()
view_counts = Counter()
target_counts = Counter()

records = []

for video in video_files:

    parts = video.relative_to(DATASET_PATH).parts
    lower_parts = [p.lower() for p in parts]

    # Find good/bad folder
    quality_index = None

    for i, part in enumerate(lower_parts):
        if part in ("good", "bad"):
            quality_index = i
            break

    if quality_index is None or quality_index == 0:
        continue

    exercise = parts[quality_index - 1]
    quality = lower_parts[quality_index]

    view = (
        parts[quality_index + 1]
        if quality_index + 1 < len(parts) - 1
        else "unknown"
    )

    exercise_lower = exercise.lower()

    if "squat" in exercise_lower:
        target = "squat"

    elif "bicep" in exercise_lower or "curl" in exercise_lower:
        target = "bicep_curl"

    else:
        target = "other"

    # Extract participant ID if present
    match = re.search(r"subject[_-]?(\d+)", video.stem, re.I)
    participant = match.group(1) if match else "unknown"

    exercise_counts[exercise] += 1
    quality_counts[quality] += 1
    view_counts[view] += 1

    if target != "other":
        target_counts[(target, quality, view)] += 1

    records.append([
        str(video),
        exercise,
        quality,
        view,
        target,
        participant
    ])

# Save complete metadata
with open("dataset_summary.csv", "w", newline="", encoding="utf-8") as f:

    writer = csv.writer(f)

    writer.writerow([
        "video_path",
        "exercise",
        "quality",
        "camera_view",
        "target_exercise",
        "participant_id"
    ])

    writer.writerows(records)

print("\n========== DATASET SUMMARY ==========")

print("\nTotal videos:", len(video_files))
print("Videos with good/bad folder:", len(records))

print("\nEXERCISE COUNTS:")
for name, count in sorted(exercise_counts.items()):
    print(name, ":", count)

print("\nQUALITY COUNTS:")
for name, count in sorted(quality_counts.items()):
    print(name, ":", count)

print("\nTARGET EXERCISE COUNTS:")
for key, count in sorted(target_counts.items()):
    print(key, ":", count)

print("\nSaved: dataset_summary.csv")
print("Dataset summary completed.")
