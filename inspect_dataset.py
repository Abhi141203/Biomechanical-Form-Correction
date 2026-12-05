
import os
from pathlib import Path
import csv

# Project dataset directory
DATASET_PATH = Path("dataset")

# Find all MP4 files
video_files = list(DATASET_PATH.rglob("*.mp4"))

print("=" * 55)
print("BIOMECHANICAL DATASET INSPECTION")
print("=" * 55)

print("\nDataset location:", DATASET_PATH.resolve())
print("Total MP4 videos:", len(video_files))

# Show first 25 video paths
print("\nFIRST 25 VIDEO FILES:")
for video in video_files[:25]:
    print(video.relative_to(DATASET_PATH))

# Count video files by folder
folder_counts = {}

for video in video_files:
    folder = str(video.parent.relative_to(DATASET_PATH))
    folder_counts[folder] = folder_counts.get(folder, 0) + 1

print("\nVIDEO COUNTS BY FOLDER:")

for folder, count in sorted(folder_counts.items()):
    print(f"{folder}: {count} videos")

# Save inventory
with open("dataset_inventory.csv", "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["Video Path", "Filename", "Parent Folder"])

    for video in video_files:
        writer.writerow([
            str(video),
            video.name,
            video.parent.name
        ])

print("\nInventory saved as dataset_inventory.csv")

if len(video_files) == 0:
    print("\nNo MP4 files found.")
    print("Check the extraction location.")
else:
    print("\nDataset inspection completed!")
