# DecodeLabs Project 2 — Automated Quality Inspection (Computer Vision)

## Project Goal
Build an automated optical inspection system that detects defective
parts on a conveyor belt using OpenCV and Python.

## IPO Architecture (from PDF)
| Stage      | What it does                        | OpenCV Function                          |
|------------|-------------------------------------|------------------------------------------|
| Input      | Flatten to grayscale intensity      | cv2.cvtColor                             |
| Pre-process| Smooth + Binarize                   | cv2.GaussianBlur, cv2.threshold          |
| Topology   | Trace part boundary                 | cv2.findContours                         |
| Measurement| Convex hull + measure defect gaps   | cv2.convexHull, cv2.convexityDefects     |
| Output     | PASS/FAIL verdict + bounding box    | cv2.rectangle, cv2.putText               |

## Setup
```bash
pip install -r requirements.txt
```

## Run
```bash
cd src

# Full demo (generates 20 synthetic gear images + runs inspection)
python main.py

# Inspect a single image
python main.py --image path/to/image.jpg

# Inspect a folder of images
python main.py --folder path/to/folder/

# Show 5-stage pipeline window
python main.py --image path/to/image.jpg --pipeline

# Live webcam inspection
python main.py --live

# Adjust defect sensitivity (default 15.0 pixels)
python main.py --threshold 10.0
```

## Output
- `output/` — annotated images with bounding boxes
- `output/inspection_report.json` — full JSON inspection report

## Key Concepts for Viva
- **Grayscale**: Converts 3-channel BGR to 1-channel intensity matrix
- **Gaussian Blur**: Linear spatial convolution suppresses high-frequency noise
- **Thresholding**: Binarizes image — part becomes white, background black
- **findContours**: Groups edge pixels into boundary vectors (RETR_EXTERNAL = outermost only)
- **convexHull**: Rubber band concept — smallest convex shape enclosing the contour
- **convexityDefects**: Measures gaps between contour and hull (distance / 256.0 = actual pixels)
- **PASS/FAIL**: If defect depth > threshold → FAIL + red bounding box drawn
- **Triple verification**: 3 consecutive FAIL frames reduces false rejection by 28%
