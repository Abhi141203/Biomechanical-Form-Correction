# Biomechanical Form Correction Using Computer Vision

## Project Overview
A Python-based prototype that uses computer vision and human pose estimation to analyse exercise movements and provide basic feedback on exercise form.

## Technologies Used
- Python 3.11
- OpenCV
- MediaPipe Pose
- NumPy
- Pandas
- SciPy

## Features
- Human pose landmark detection
- Joint-angle calculation
- Squat analysis
- Bicep curl analysis
- Repetition counting
- Basic exercise-form feedback
- CSV-based result analysis

## Installation
Install dependencies using:

```bash
pip install -r requirements.txt
```

## How It Works
1. Processes exercise video or webcam input.
2. Detects body landmarks using MediaPipe Pose.
3. Calculates selected joint angles.
4. Analyses exercise movements.
5. Counts repetitions and provides basic feedback.
6. Saves analysis results in CSV files.

## Limitations
- This is an educational prototype.
- Results may be affected by camera position, lighting and body visibility.
- The system is not clinically validated.
- Feedback is based on programmed rules, not medical advice.

## Future Improvements
- Improve pose tracking and angle calculations.
- Add more exercise types.
- Improve movement classification.
- Develop a user-friendly interface.