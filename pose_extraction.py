
import cv2
import mediapipe as mp
import pandas as pd
from pathlib import Path

# Project configuration
INPUT_FILE = "validated_dataset.csv"
OUTPUT_FILE = "pose_landmarks.csv"

FRAME_INTERVAL = 3

mp_pose = mp.solutions.pose

# Prepare landmark column names
landmark_names = [
    landmark.name.lower()
    for landmark in mp_pose.PoseLandmark
]

columns = [
    "video_path",
    "exercise",
    "quality",
    "view",
    "subject_id",
    "frame_number",
    "timestamp_seconds"
]

for name in landmark_names:
    for coordinate in ["x", "y", "z", "visibility"]:
        columns.append(f"{name}_{coordinate}")


def extract_landmarks():

    df = pd.read_csv(INPUT_FILE)

    print("Total videos:", len(df))

    # Start fresh
    pd.DataFrame(columns=columns).to_csv(
        OUTPUT_FILE, index=False
    )

    successful_videos = 0
    failed_videos = 0
    detected_frames = 0

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as pose:

        for index, row in df.iterrows():

            video_path = Path(row["video_path"])

            cap = cv2.VideoCapture(str(video_path))

            if not cap.isOpened():
                print("Cannot open:", video_path)
                failed_videos += 1
                continue

            fps = cap.get(cv2.CAP_PROP_FPS)

            if fps <= 0:
                fps = 30.0

            frame_number = 0
            video_records = []

            while True:

                success, frame = cap.read()

                if not success:
                    break

                if frame_number % FRAME_INTERVAL == 0:

                    rgb_frame = cv2.cvtColor(
                        frame, cv2.COLOR_BGR2RGB
                    )

                    results = pose.process(rgb_frame)

                    if results.pose_landmarks:

                        record = {
                            "video_path": str(video_path),
                            "exercise": row["exercise"],
                            "quality": row["quality"],
                            "view": row["view"],
                            "subject_id": row["subject_id"],
                            "frame_number": frame_number,
                            "timestamp_seconds": frame_number / fps
                        }

                        for landmark_name, landmark in zip(
                            landmark_names,
                            results.pose_landmarks.landmark
                        ):

                            record[f"{landmark_name}_x"] = landmark.x
                            record[f"{landmark_name}_y"] = landmark.y
                            record[f"{landmark_name}_z"] = landmark.z
                            record[f"{landmark_name}_visibility"] = (
                                landmark.visibility
                            )

                        video_records.append(record)
                        detected_frames += 1

                frame_number += 1

            cap.release()

            if video_records:

                pd.DataFrame(
                    video_records,
                    columns=columns
                ).to_csv(
                    OUTPUT_FILE,
                    mode="a",
                    header=False,
                    index=False
                )

                successful_videos += 1
            else:
                failed_videos += 1

            print(
                f"Processed {index + 1}/{len(df)}: "
                f"{video_path.name}"
            )

    print("\n========== EXTRACTION SUMMARY ==========")
    print("Videos processed successfully:", successful_videos)
    print("Videos without detected poses:", failed_videos)
    print("Frames with detected poses:", detected_frames)
    print("Output file:", OUTPUT_FILE)


if __name__ == "__main__":
    extract_landmarks()
