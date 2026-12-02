"""
Guardian Eye — FastAPI WebSocket Backend
==========================================
Serves:
  GET /          → ui.html (the dashboard)
  WS  /ws        → per-frame analysis endpoint

Frame flow:
  Browser  →  base64 JPEG  →  FastAPI
  FastAPI  →  OpenCV / MediaPipe / DMS analyzers
           →  JSON { metrics + annotated_frame (base64) }  →  Browser
"""

import base64
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse

# ---------------------------------------------------------------------------
# Resolve sibling-module imports when running as a script or via uvicorn
# ---------------------------------------------------------------------------
HERE = Path(__file__).parent.resolve()
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from attention_scorer import AttentionScorer as AttScorer
from eye_detector import EyeDetector as EyeDet
from pose_estimation import HeadPoseEstimator as HeadPoseEst
from utils import get_landmarks, load_camera_parameters

# ---------------------------------------------------------------------------
# Default threshold values (mirrors parser.py defaults)
# ---------------------------------------------------------------------------
DEFAULT = dict(
    ear_thresh=0.20,
    ear_time_thresh=1.5,
    gaze_thresh=0.02,
    gaze_time_thresh=1.5,
    perclos_thresh=0.2,
    perclos_time_period=30.0,
    roll_thresh=20.0,
    pitch_thresh=20.0,
    yaw_thresh=20.0,
    pose_time_thresh=2.5,
    yawn_thresh=0.5,
    yawn_time_thresh=3.0,
    yawn_window=60.0,
    distraction_time_thresh=2.0,
)

# ---------------------------------------------------------------------------
# Initialise MediaPipe detector (Tasks API or legacy FaceMesh)
# ---------------------------------------------------------------------------
def _build_detector():
    """Return (detector, is_tasks_api)."""
    if hasattr(mp, "solutions"):
        det = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            refine_landmarks=True,
        )
        return det, False

    # --- Tasks API fallback ---
    try:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision
    except Exception:
        raise RuntimeError("No compatible MediaPipe API found.")

    model_dir = Path.home() / ".mediapipe" / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "face_landmarker.task"

    if not model_path.exists():
        import urllib.request
        urls = [
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker.task",
            "https://storage.googleapis.com/mediapipe-assets/face_landmarker.task",
        ]
        for url in urls:
            try:
                urllib.request.urlretrieve(url, model_path)
                break
            except Exception:
                pass

    base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
    options = mp_vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
    )
    det = mp_vision.FaceLandmarker.create_from_options(options)
    return det, True


# ---------------------------------------------------------------------------
# Build all DMS components once at startup
# ---------------------------------------------------------------------------
detector, IS_TASKS_API = _build_detector()

eye_det = EyeDet(show_processing=False)

# camera params (none by default; swap with load_camera_parameters if needed)
camera_matrix, dist_coeffs = None, None

head_pose = HeadPoseEst(
    show_axis=True,
    camera_matrix=camera_matrix,
    dist_coeffs=dist_coeffs,
)

# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------
app = FastAPI(title="Guardian Eye DMS")


@app.get("/")
async def serve_ui():
    """Serve the dashboard HTML."""
    ui_path = HERE / "ui.html"
    return FileResponse(str(ui_path), media_type="text/html")


@app.get("/health")
async def health():
    return JSONResponse({"status": "ok"})


# ---------------------------------------------------------------------------
# Per-connection state factory
# ---------------------------------------------------------------------------
def _make_scorer() -> AttScorer:
    return AttScorer(
        t_now=time.perf_counter(),
        **DEFAULT,
    )


# ---------------------------------------------------------------------------
# Helper: extract landmarks from a Tasks-API result
# ---------------------------------------------------------------------------
def _tasks_landmarks(faces):
    if not faces:
        return None
    mock_lms = []
    for face_landmarks in faces:
        pts = getattr(face_landmarks, "landmark", face_landmarks)
        obj = type("_F", (), {})()
        obj.landmark = []
        for lm in pts:
            p = type("_P", (), {})()
            p.x = lm.x
            p.y = lm.y
            p.z = getattr(lm, "z", 0.0)
            obj.landmark.append(p)
        mock_lms.append(obj)
    return get_landmarks(mock_lms)


# ---------------------------------------------------------------------------
# WebSocket endpoint — one connection = one monitoring session
# ---------------------------------------------------------------------------
@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket):
    await websocket.accept()

    scorer = _make_scorer()
    prev_time = time.perf_counter()
    fps = 0.0

    try:
        while True:
            # ----------------------------------------------------------------
            # 1. Receive a base64-encoded JPEG frame from the browser
            # ----------------------------------------------------------------
            raw = await websocket.receive_text()

            # Strip the data-URL prefix if present
            if "," in raw:
                raw = raw.split(",", 1)[1]

            img_bytes = base64.b64decode(raw)
            nparr = np.frombuffer(img_bytes, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if frame is None:
                await websocket.send_json({"error": "invalid_frame"})
                continue

            # ----------------------------------------------------------------
            # 2. Timing / FPS
            # ----------------------------------------------------------------
            t_now = time.perf_counter()
            elapsed = t_now - prev_time
            prev_time = t_now
            if elapsed > 0:
                fps = round(1.0 / elapsed, 1)

            frame_size = (frame.shape[1], frame.shape[0])

            # ----------------------------------------------------------------
            # 3. Prepare colour (RGB) input for MediaPipe + grayscale for gaze
            # ----------------------------------------------------------------
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray3 = np.stack([gray, gray, gray], axis=2)  # kept for gaze score

            # ----------------------------------------------------------------
            # 4. Face landmark detection  (must use true RGB, not grayscale)
            # ----------------------------------------------------------------
            landmarks = None
            if not IS_TASKS_API:
                lms = detector.process(frame_rgb).multi_face_landmarks
                if lms:
                    landmarks = get_landmarks(lms)
            else:
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                result = detector.detect_for_video(mp_img, int(t_now * 1000))
                faces = getattr(result, "face_landmarks", None)
                landmarks = _tasks_landmarks(faces)

            # ----------------------------------------------------------------
            # 5. Default metric values
            # ----------------------------------------------------------------
            ear = None
            gaze = None
            roll = pitch = yaw = None
            mouth_ratio = None
            yawn_count = 0
            yawn_freq = 0.0
            gaze_angle = None
            gd_state = "Front"
            soa_state = "Attentive"
            perclos_score = 0.0
            tired = False
            asleep = looking_away = distracted = False
            drunk_score = 0.0
            drunk_status = "Sober"
            drunk_metrics = {}
            face_detected = landmarks is not None

            # ----------------------------------------------------------------
            # 6. Run DMS analysers when a face is found
            # ----------------------------------------------------------------
            if landmarks is not None:
                # Draw eye keypoints onto frame
                eye_det.show_eye_keypoints(
                    color_frame=frame, landmarks=landmarks, frame_size=frame_size
                )

                ear = eye_det.get_EAR(landmarks=landmarks)
                tired, perclos_score = scorer.get_rolling_PERCLOS(t_now, ear)

                gaze = eye_det.get_Gaze_Score(
                    frame=gray3, landmarks=landmarks, frame_size=frame_size
                )

                frame_det, roll, pitch, yaw = head_pose.get_pose(
                    frame=frame, landmarks=landmarks, frame_size=frame_size
                )
                if frame_det is not None:
                    frame = frame_det

                asleep, looking_away, distracted = scorer.eval_scores(
                    t_now=t_now,
                    ear_score=ear,
                    gaze_score=gaze,
                    head_roll=roll,
                    head_pitch=pitch,
                    head_yaw=yaw,
                )

                mouth_ratio = eye_det.get_mouth_ratio(landmarks=landmarks)
                yawn_count, yawn_freq = scorer.update_yawn(
                    t_now=t_now, mouth_ratio=mouth_ratio
                )
                gaze_angle = eye_det.get_EGD_angle(landmarks=landmarks)

                flush_ratio = eye_det.get_facial_flushing_ratio(
                    frame=frame, landmarks=landmarks, frame_size=frame_size
                )

                drunk_score, drunk_status, drunk_metrics = scorer.update_drunk_metrics(
                    t_now=t_now,
                    ear_score=ear,
                    theta=gaze_angle,
                    roll=roll,
                    pitch=pitch,
                    yaw=yaw,
                    flush_ratio=flush_ratio,
                )

                soa_state, gd_state, gaze_angle = scorer.eval_attention_status(
                    t_now=t_now,
                    perclos_score=perclos_score,
                    YF=yawn_freq,
                    yaw=float(yaw[0]) if yaw is not None else 0.0,
                    theta=gaze_angle if gaze_angle is not None else 0.0,
                    drunk_score=drunk_score,
                )

            # ----------------------------------------------------------------
            # 7. Encode annotated frame as JPEG → base64
            # ----------------------------------------------------------------
            _, buf = cv2.imencode(
                ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75]
            )
            frame_b64 = base64.b64encode(buf).decode("utf-8")

            # ----------------------------------------------------------------
            # 8. Build and send the JSON payload
            # ----------------------------------------------------------------
            def _f(v, digits=3):
                """Safely format a float or numpy scalar."""
                if v is None:
                    return None
                try:
                    return round(float(v), digits)
                except Exception:
                    return None

            def _arr(v):
                """Extract first scalar from a numpy array or return float."""
                if v is None:
                    return None
                try:
                    return round(float(np.ravel(v)[0]), 2)
                except Exception:
                    return None

            payload = {
                "fps": fps,
                "face_detected": face_detected,
                # Eye / blink metrics
                "ear": _f(ear),
                "tired": bool(tired),
                "asleep": bool(asleep),
                # Gaze
                "gaze": _f(gaze),
                "gaze_angle": _f(gaze_angle, 1),
                "gaze_direction": gd_state,
                "looking_away": bool(looking_away),
                # PERCLOS
                "perclos": _f(perclos_score),
                # Yawn
                "mouth_ratio": _f(mouth_ratio),
                "yawn_count": int(yawn_count),
                "yawn_freq": _f(yawn_freq, 2),
                # Head pose
                "roll": _arr(roll),
                "pitch": _arr(pitch),
                "yaw": _arr(yaw),
                "distracted": bool(distracted),
                # Drunk / Impairment Metrics
                "drunk_score": _f(drunk_score, 2),
                "drunk_status": drunk_status,
                "drunk_alert": bool(drunk_score >= scorer.drunk_thresh),
                "hgn_score": _f(drunk_metrics.get("hgn_score", 0.0), 2),
                "sway_score": _f(drunk_metrics.get("sway_score", 0.0), 2),
                "flush_score": _f(drunk_metrics.get("flush_score", 0.0), 2),
                # Unified attention status
                "soa_state": soa_state,
                # Annotated video frame
                "frame": "data:image/jpeg;base64," + frame_b64,
            }

            await websocket.send_json(payload)


    except WebSocketDisconnect:
        pass
    except Exception as exc:
        print(f"[WS] Error: {exc}")


# ---------------------------------------------------------------------------
# Entry-point (python app.py)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info",
    )
