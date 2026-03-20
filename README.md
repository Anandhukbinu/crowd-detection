# 🎯 Real-Time Crowd Detection & Overcrowding Alert System

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-ff69b4)](https://github.com/ultralytics/ultralytics)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green?logo=opencv)](https://opencv.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A **real-time computer vision system** that detects people in crowded areas using **YOLOv8** and automatically triggers alerts when overcrowding thresholds are exceeded. Designed to work with webcams, IP cameras (RTSP), CCTV streams, and phone cameras.

---

## 📸 Demo

> *(Add a screenshot or GIF of your output here — recruiters love visuals!)*

| Safe Zone | Overcrowded Zone |
|-----------|-----------------|
| 🟢 Green bounding boxes | 🔴 Red bounding boxes + Alert Banner |

---

## ✨ Features

- 🔍 **YOLOv8-powered** person detection (nano model for real-time performance)
- 👥 **Proximity-based overcrowding analysis** — flags clusters of people too close together
- 📡 **Multi-source support** — webcam, phone camera (IP Webcam), RTSP CCTV, or local video files
- 📊 **Live HUD** with people count, overcrowded zone count, and FPS
- ⚠️ **Visual alert banner** when overcrowding is detected
- 🔗 **Connection lines** drawn between people in dense zones
- 🎬 **Optional video recording** of processed output
- 🧵 **Threaded frame reading** to prevent stream lag
- ⚙️ **Fully configurable** via CLI arguments

---

## 🛠️ Tech Stack

| Technology | Purpose |
|------------|---------|
| Python 3.8+ | Core language |
| [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) | Object detection |
| OpenCV | Video capture, drawing, I/O |
| NumPy | Distance calculation, array ops |
| imutils | Frame resizing utility |
| Threading | Non-blocking frame capture |

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/crowd-detection.git
cd crowd-detection
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

> The YOLOv8 nano model (`yolov8n.pt`) downloads automatically on first run.

---

## ▶️ Usage

### Webcam (default)
```bash
python crowd_detection.py
```

### Phone Camera (IP Webcam App)
```bash
python crowd_detection.py --source "http://192.168.1.100:8080/video"
```

### CCTV / RTSP Stream
```bash
python crowd_detection.py --source "rtsp://user:pass@192.168.1.50:554/stream"
```

### Local Video File
```bash
python crowd_detection.py --source sample_video.mp4
```

### All Options
```
usage: crowd_detection.py [-h] [--source SOURCE] [--threshold THRESHOLD]
                           [--distance DISTANCE] [--conf CONF]
                           [--output OUTPUT] [--no-save] [--no-show]
                           [--model MODEL]

optional arguments:
  --source      Video source: webcam index, RTSP URL, HTTP URL, or file path
  --threshold   People count to trigger overcrowding alert (default: 5)
  --distance    Pixel distance between centroids to mark as "close" (default: 75)
  --conf        Detection confidence threshold (default: 0.4)
  --output      Output video path (default: output.avi)
  --no-save     Disable saving output video
  --no-show     Disable live display window (for headless servers)
  --model       YOLOv8 model variant: yolov8n.pt / yolov8s.pt / yolov8m.pt
```

---

## 📁 Project Structure

```
crowd-detection/
│
├── crowd_detection.py      # Main detection script
├── requirements.txt        # Python dependencies
├── .gitignore              # Git ignore rules
└── README.md               # This file
```

---

## ⚙️ How It Works

```
Video Frame
    │
    ▼
YOLOv8 Detection  ──────► Filter class_id == 0 (Person)
    │
    ▼
Compute Centroids
    │
    ▼
Pairwise Distance Check
    │
    ├── distance < threshold? ──► Mark as OVERCROWDED (red)
    │
    └── distance >= threshold? ─► Mark as SAFE (green)
    │
    ▼
Draw HUD + Alert Banner
    │
    ▼
Display / Save Frame
```

---

## 🔧 Configuration Tips

| Scenario | Suggested Settings |
|----------|--------------------|
| Indoors (narrow space) | `--distance 60 --threshold 3` |
| Outdoor plaza | `--distance 100 --threshold 8` |
| High-accuracy (slower) | `--model yolov8m.pt` |
| Embedded / Raspberry Pi | `--model yolov8n.pt --no-save` |

---

## 📱 Phone Camera Setup (Android)

1. Install **IP Webcam** from the Play Store
2. Start server in the app
3. Note the IP address shown (e.g., `192.168.1.100:8080`)
4. Run: `python crowd_detection.py --source "http://192.168.1.100:8080/video"`

---

## 🔮 Future Improvements

- [ ] Heatmap overlay for crowd density visualization  
- [ ] SMS / Email alerts on overcrowding detection  
- [ ] Web dashboard with live stream (Flask/FastAPI)  
- [ ] Dwell time tracking per zone  
- [ ] Multi-camera support  
- [ ] Export analytics to CSV/JSON  

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

## 🙌 Acknowledgements

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [OpenCV](https://opencv.org/)

---

> ⭐ If you found this project helpful, please consider giving it a star!
