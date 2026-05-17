# Potato Detection & Counting System

Real-time potato detection and counting system for factory production lines using OpenCV.

## Overview

This project detects and counts potatoes as they travel through a production line machine using computer vision. The system is optimized for low latency and high speed to handle fast-moving conveyor belts.

## Project Structure

```
projj/
├── main.py                 # Entry point
├── requirements.txt        # Dependencies
├── README.md               # This file
├── config/
│   └── settings.json       # Configuration file
├── src/
│   ├── __init__.py         # Package init
│   ├── detector.py        # Detection module (MOG2 + contour)
│   └── tracker.py         # Tracking module (object tracking)
└── output/
    └── count.txt           # Output file (generated)
```

## Requirements

- Python 3.8+

## Installation

### 1. Clone the repository
```bash
git clone <your-repo-url>
cd projj
```

### 2. Create virtual environment
```bash
# Windows
python -m venv env
env\Scripts\activate

# Linux/Mac
python -m venv env
source env/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

## Quick Start

```bash
python main.py
```

## Quick Start

```bash
python main.py
```

## How It Works

### Detection Pipeline

1. **Frame Capture** — Capture frames from camera/video input
2. **Preprocessing** — Convert to grayscale, apply Gaussian blur
3. **Background Subtraction** — Use MOG2 to isolate moving objects
4. **Contour Detection** — Find contours matching potato shape/size
5. **Filtering** — Filter by area and circularity (potatoes are round)
6. **Tracking** — Track detected potatoes across frames (avoid double-counting)
7. **Count Storage** — Write count to `output/count.txt`

### Speed Optimizations

- **Frame Skipping** — Process every Nth frame (configurable)
- **Background Subtraction** — MOG2 is efficient for moving object detection
- **Contour Approximation** — Reduces computation
- **Minimal Dependencies** — Only OpenCV + NumPy

## Configuration

Edit `config/settings.json`:

```json
{
    "detection": {
        "min_potato_area": 500,
        "max_potato_area": 50000,
        "min_circularity": 0.3,
        "tracking_distance": 50
    },
    "camera": {
        "video_source": 0,
        "frame_skip": 2,
        "show_debug": true
    },
    "roi": {
        "y_start": 100,
        "y_end": 400
    },
    "output": {
        "count_file": "output/count.txt"
    }
}
```

### Parameters

| Parameter | Description |
|-----------|-------------|
| `video_source` | 0 = webcam, or path to video file, or RTSP URL |
| `frame_skip` | Process every Nth frame (higher = faster, less accurate) |
| `min_potato_area` | Minimum contour area to consider a potato |
| `max_potato_area` | Maximum contour area |
| `min_circularity` | 0-1, higher = only very round objects (potatoes) |
| `tracking_distance` | Max pixels to track same potato between frames |

## Output

The system writes to `output/count.txt`:

```
Total Potatoes Detected: 42
Last Updated: 2026-05-16 10:30:45
```

## Usage Modes

### Webcam
```json
"video_source": 0
```

### Video File
```json
"video_source": "factory_video.mp4"
```

### RTSP Camera Stream
```json
"video_source": "rtsp://192.168.1.100:554/stream"
```

## Hardware Recommendations

- **Camera**: Industrial camera with ≥30 FPS (60+ FPS for fast lines)
- **Lighting**: Consistent overhead lighting, avoid shadows

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Too many false positives | Increase `min_potato_area` or `min_circularity` |
| Missing detections | Lower thresholds, check lighting |
| Slow performance | Increase `frame_skip` |
| Double counting | Increase `tracking_distance` |

## License

MIT