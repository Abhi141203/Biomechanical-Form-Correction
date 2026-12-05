
from pathlib import Path
import pandas as pd
import re

# Dataset folder
DATASET_ROOT = Path("dataset")

# Only these two exercises are included
TARGET_EXERCISES = {"squat", "bicep_curl"}
QUALITIES = {"good", "bad"}
VIEWS = {"front", "side", "diagonal"}

records = []
skipped = 0

for video in DATASET_ROOT.rglob("*.mp4"):

    parts = [p.lower().replace(" ", "_") for p in video.parts]

    exercise = next(
        (x for x in TARGET_EXERCISES if x in parts),
        None
    )

    quality = next(
        (x for x in QUALITIES if x in parts),
        None
    )

    view = next(
        (x for x in VIEWS if x in parts),
        None
    )

    # Extract participant ID from filename
    match = re.search(r"subject[_-]?(\d+)", video.name.lower())
    subject_id = match.group(1) if match else "unknown"

    if exercise and quality and view:
        records.append({
            "video_path": str(video.resolve()),
            "filename": video.name,
            "exercise": exercise,
            "quality": quality,
            "view": view,
            "subject_id": subject_id
        })
    else:
        skipped += 1

df = pd.DataFrame(records)

output_file = Path("filtered_dataset.csv")
df.to_csv(output_file, index=False)

print("\n========== FILTERED DATASET ==========")
print("Selected videos:", len(df))
print("Skipped videos:", skipped)

if not df.empty:
    print("\nEXERCISE COUNTS:")
    print(df["exercise"].value_counts())

    print("\nQUALITY COUNTS:")
    print(df["quality"].value_counts())

    print("\nEXERCISE / QUALITY / VIEW COUNTS:")
    print(
        df.groupby(
            ["exercise", "quality", "view"]
        ).size().to_string()
    )

    print("\nUnique participants:",
          df["subject_id"].nunique())

    print("\nUnknown participant IDs:",
          (df["subject_id"] == "unknown").sum())

    print("\nSaved:", output_file.resolve())

else:
    print("No matching videos found.")
    print("Check the dataset folder structure.")
