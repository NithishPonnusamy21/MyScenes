# CharacterSceneExtractor

A Python CLI tool that detects a specific character in a video and generates a report of their appearance timecodes.

## Prerequisites

### System Dependencies
This tool relies on `face_recognition`, which depends on `dlib`. `dlib` requires a C++ compiler and CMake to install.

**MacOS:**
```bash
brew install cmake
```

**Ubuntu/Debian:**
```bash
sudo apt-get update
sudo apt-get install build-essential cmake
```

**Windows:**
Install Visual Studio with C++ development support.

### Python Dependencies
Install the required Python packages:

```bash
pip install -r requirements.txt
```

## Usage

Run the script with the following arguments:

- `--video_path`: Path to the video file to analyze.
- `--sample_dir`: Directory containing 2-5 reference images of the target person.
- `--output_file`: Path where the report will be saved.

### Example

```bash
python CharacterSceneExtractor.py \
  --video_path ./videos/movie.mp4 \
  --sample_dir ./samples/john_doe \
  --output_file ./reports/john_doe_report.txt
```

## Output Format

The output file will look like this:

```text
# [movie.mp4] - Character Detection Report
00:00:15.123 - 00:00:28.456 (Duration: 13.333s)
00:01:05.789 - 00:01:45.002 (Duration: 39.213s)
```

## Notes
- The script resizes frames to 1/4 resolution during processing to improve speed.
- A "segment" assumes continuity if detections are within 1 second of each other, to handle brief occlusions or missed detections.
