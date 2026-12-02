# Guardian Eye — Real-Time Driver Monitoring System (DMS)

A real-time, webcam-based **Driver Monitoring System (DMS)** built with **Python, OpenCV, MediaPipe (478 3D facial landmarks), and FastAPI WebSockets**. It analyzes facial, ocular, and head-pose cues on standard CPU hardware to detect driver drowsiness, distraction, yawning, and impairment.

---

## Key Features

- **Drowsiness & Fatigue Detection:** Computes **Eye Aspect Ratio (EAR)** and **30-second rolling PERCLOS** (Percentage of Eye Closure) to detect microsleep and fatigue.
- **Gaze & Eye Deviation Tracking:** Tracks iris landmarks to compute **Gaze Score** and **Eye Gaze Deviation (EGD) angle** for looking-away alerts.
- **3D Head Pose Estimation:** Maps facial landmarks to a 3D canonical face model via OpenCV `solvePnP` to estimate **Roll, Pitch, and Yaw** angles for distraction detection.
- **Yawn Detection:** Computes **Mouth Opening Ratio (MOR)** and tracks yawn frequency over a rolling window.
- **Impairment Monitoring:** Evaluates erratic gaze/head-sway variance and facial flushing ratio to flag potential driver impairment.
- **Real-Time Web Dashboard (`app.py` + `ui.html`):** Streams base64-encoded video frames and live telemetry over **FastAPI WebSockets** with visual status alerts and audio alarms.
- **Dual MediaPipe Compatibility:** Supports both legacy `mp.solutions.face_mesh` and MediaPipe `0.10+` Tasks API (`FaceLandmarker`).

---

## Tech Stack

- **Computer Vision:** OpenCV, MediaPipe, NumPy
- **Backend & Streaming:** FastAPI, Uvicorn, WebSockets
- **Frontend Dashboard:** HTML5, CSS, JavaScript

---

## Project Structure

```text
Driver-State-Detection/
├── driver_state_detection/
│   ├── app.py                # FastAPI + WebSocket server (/ws, /, /health)
│   ├── ui.html               # Real-time web dashboard & audio/visual alerts
│   ├── main.py               # Standalone OpenCV CLI entrypoint
│   ├── attention_scorer.py   # Multi-temporal scoring engine (PERCLOS, yawn, impairment)
│   ├── eye_detector.py       # EAR, gaze score, EGD angle, MOR & flushing metrics
│   ├── pose_estimation.py    # 3D head pose estimation using OpenCV solvePnP
│   ├── face_geometry.py      # 3D canonical face geometry helpers
│   ├── parser.py             # CLI argument parser
│   ├── utils.py              # Landmark & camera parameter utilities
│   ├── camera_params.json    # Sample camera calibration parameters
│   └── test_impairment.py    # Unit tests for impairment, yawn, and gaze logic
├── camera_calibration/       # Camera calibration script & chessboard pattern
├── requirements.txt          # Pip dependencies
├── pyproject.toml            # Poetry configuration
└── LICENSE                   # MIT License
```

---

## Setup & Installation

**1. Clone the repository**
```bash
git clone <your-repo-url>
cd Driver-State-Detection
```

**2. Create & activate a virtual environment (recommended)**
```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```
*(Or using Poetry: `poetry install`)*

---

## Usage

### Option 1: Real-Time Web Dashboard (Recommended)
```bash
cd driver_state_detection
python app.py
```
Then open **`http://localhost:8000`** in your browser and allow webcam access.

### Option 2: Standalone OpenCV Window (CLI)
```bash
cd driver_state_detection
python main.py
```
To view configurable thresholds and options:
```bash
python main.py --help
```

### Run Unit Tests
```bash
python driver_state_detection/test_impairment.py
```

---

## Team & Contributors

| Contributor | Role / Contribution | GitHub |
| :--- | :--- | :--- |
| **AtiyaBapuji** | Web Dashboard (`app.py`, `ui.html`), Vision Core (`main.py`, `utils.py`), Testing (`test_impairment.py`) & Integration | [@AtiyaBapuji](https://github.com/AtiyaBapuji) |
| **aditichunara916-dev** | Eye & Drowsiness (`eye_detector.py`, PERCLOS) | [@aditichunara916-dev](https://github.com/aditichunara916-dev) |
| **Stormtechnerd** | Head Pose & Impairment (`pose_estimation.py`, `attention_scorer.py`) | [@Stormtechnerd](https://github.com/Stormtechnerd) |

---

## License & Acknowledgments

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.  
Portions of the core landmark and scoring pipeline are built upon [e-candeloro/Driver-State-Detection](https://github.com/e-candeloro/Driver-State-Detection).
