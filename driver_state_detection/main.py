import time
import pprint

import cv2
import mediapipe as mp
import numpy as np

from attention_scorer import AttentionScorer as AttScorer
from eye_detector import EyeDetector as EyeDet
from parser import get_args
from pose_estimation import HeadPoseEstimator as HeadPoseEst
from utils import get_landmarks, load_camera_parameters


def main():
    args = get_args()

    if not cv2.useOptimized():
        try:
            cv2.setUseOptimized(True)  # set OpenCV optimization to True
        except Exception as e:
            print(
                f"OpenCV optimization could not be set to True, the script may be slower than expected.\nError: {e}"
            )

    if args.camera_params:
        camera_matrix, dist_coeffs = load_camera_parameters(args.camera_params)
    else:
        camera_matrix, dist_coeffs = None, None

    if args.verbose:
        print("Arguments and Parameters used:\n")
        pprint.pp(vars(args), indent=4)
        print("\nCamera Matrix:")
        pprint.pp(camera_matrix, indent=4)
        print("\nDistortion Coefficients:")
        pprint.pp(dist_coeffs, indent=4)
        print("\n")

    """instantiation of mediapipe face mesh model. This model give back 478 landmarks
    if the rifine_landmarks parameter is set to True. 468 landmarks for the face and
    the last 10 landmarks for the irises
    """
    # Create the detector depending on the installed MediaPipe API.
    # Older MediaPipe versions expose `mp.solutions.face_mesh.FaceMesh`.
    # Newer MediaPipe (0.10+) uses the Tasks API and does not expose `solutions`.
    is_tasks_api = False
    Detector = None
    if hasattr(mp, "solutions"):
        Detector = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            refine_landmarks=True,
        )
    else:
        # Try to initialize Tasks API FaceLandmarker if a model path is provided
        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision
        except Exception:
            mp_python = None
            mp_vision = None

        if mp_vision is not None:
            # Determine model path: use CLI arg if provided, otherwise try to auto-download
            model_path = args.face_landmarker_model
            if not model_path:
                from pathlib import Path
                import urllib.request

                candidate_urls = [
                    # Candidate URLs (may change over time). We try several and stop on first success.
                    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker.task",
                    "https://storage.googleapis.com/mediapipe-assets/face_landmarker.task",
                    "https://storage.googleapis.com/mediapipe/face_landmarker.task",
                ]

                model_dir = Path.home() / ".mediapipe" / "models"
                model_dir.mkdir(parents=True, exist_ok=True)
                model_path = model_dir / "face_landmarker.task"

                for url in candidate_urls:
                    try:
                        print(f"Attempting to download FaceLandmarker model from {url} ...")
                        urllib.request.urlretrieve(url, model_path)
                        print(f"Downloaded model to {model_path}")
                        break
                    except Exception as e:
                        print(f"Failed to download from {url}: {e}")

                if not model_path.exists():
                    print("Automatic model download failed.")
                    print("Please provide a .task model using --face_landmarker_model, e.g:")
                    print("  python main.py --face_landmarker_model path/to/face_landmarker.task")
                    raise SystemExit(1)

            try:
                base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
                options = mp_vision.FaceLandmarkerOptions(
                    base_options=base_options,
                    running_mode=mp_vision.RunningMode.VIDEO,
                    num_faces=1,
                    min_face_detection_confidence=0.5,
                )
                Detector = mp_vision.FaceLandmarker.create_from_options(options)
                is_tasks_api = True
            except Exception as e:
                print(f"Failed to create Tasks FaceLandmarker: {e}")
                raise SystemExit(1)
        else:
            print("Detected MediaPipe without `solutions` API (Tasks API present or missing).")
            print("This script expects the legacy `mp.solutions.face_mesh.FaceMesh` API by default.")
            print("To run with the Tasks API, provide a Face Landmarker .task model via the `--face_landmarker_model` argument.")
            print("Example: python main.py --face_landmarker_model path/to/face_landmarker.task")
            raise SystemExit(1)

    # instantiation of the Eye Detector and Head Pose estimator objects
    Eye_det = EyeDet(show_processing=args.show_eye_proc)

    Head_pose = HeadPoseEst(
        show_axis=args.show_axis, camera_matrix=camera_matrix, dist_coeffs=dist_coeffs
    )

    # timing variables
    prev_time = time.perf_counter()
    fps = 0.0  # Initial FPS value

    t_now = time.perf_counter()

    # instantiation of the attention scorer object, with the various thresholds
    # NOTE: set verbose to True for additional printed information about the scores
    Scorer = AttScorer(
        t_now=t_now,
        ear_thresh=args.ear_thresh,
        gaze_thresh=args.gaze_thresh,
        perclos_thresh=0.2,
        perclos_time_period=args.perclos_time_period,
        roll_thresh=args.roll_thresh,
        pitch_thresh=args.pitch_thresh,
        yaw_thresh=args.yaw_thresh,
        ear_time_thresh=args.ear_time_thresh,
        gaze_time_thresh=args.gaze_time_thresh,
        pose_time_thresh=args.pose_time_thresh,
        verbose=args.verbose,
        yawn_thresh=args.yawn_thresh,
        yawn_time_thresh=args.yawn_time_thresh,
        yawn_window=args.yawn_window,
        distraction_time_thresh=args.distraction_time_thresh,
    )


    # capture the input from the default system camera (camera number 0)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():  # if the camera can't be opened exit the program
        print("Cannot open camera")
        exit()

    # time.sleep(0.01)  # To prevent zero division error when calculating the FPS

    while True:  # infinite loop for webcam video capture
        # get current time in seconds
        t_now = time.perf_counter()

        # Calculate the time taken to process the previous frame
        elapsed_time = t_now - prev_time
        prev_time = t_now

        # calculate FPS
        if elapsed_time > 0:
            fps = np.round(1 / elapsed_time, 3)

        ret, frame = cap.read()  # read a frame from the webcam

        if not ret:  # if a frame can't be read, exit the program
            print("Can't receive frame from camera/stream end")
            break

        # if the frame comes from webcam, flip it so it looks like a mirror.
        if args.camera == 0:
            frame = cv2.flip(frame, 2)

        # start the tick counter for computing the processing time for each frame
        e1 = cv2.getTickCount()

        # transform the BGR frame in grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # get the frame size
        frame_size = frame.shape[1], frame.shape[0]

        # apply a bilateral filter to lower noise but keep frame details. create a 3D matrix from gray image to give it to the model
        # gray = cv2.bilateralFilter(gray, 5, 10, 10)
        gray = np.expand_dims(gray, axis=2)
        gray = np.concatenate([gray, gray, gray], axis=2)

        # find the faces using the face mesh model
        landmarks = None
        if not is_tasks_api:
            lms = Detector.process(gray).multi_face_landmarks
            if args.verbose:
                print(f"Legacy FaceMesh: detected_faces={len(lms) if lms else 0}")

            if lms:  # process the frame only if at least a face is found
                landmarks = get_landmarks(lms)
                if args.verbose and landmarks is not None:
                    print(f"Legacy FaceMesh: landmarks_shape={landmarks.shape}")
        else:
            # Tasks API expects RGB frames and mp.Image input
            gray_rgb = cv2.cvtColor(gray, cv2.COLOR_BGR2RGB)
            try:
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=gray_rgb)
                detection_result = Detector.detect_for_video(mp_image, int(t_now * 1000))
                faces = getattr(detection_result, "face_landmarks", None)
            except Exception as e:
                print(f"Error running Tasks FaceLandmarker: {e}")
                faces = None

            if faces:
                if args.verbose:
                    print(f"Tasks FaceLandmarker: detected_faces={len(faces)}")
                mock_lms = []
                for face_landmarks in faces:
                    pts = getattr(face_landmarks, "landmark", face_landmarks)
                    obj = type("_F", (), {})()
                    obj.landmark = []
                    for lm in pts:
                        lm_obj = type("_P", (), {})()
                        lm_obj.x = lm.x
                        lm_obj.y = lm.y
                        lm_obj.z = getattr(lm, "z", 0.0)
                        obj.landmark.append(lm_obj)
                    mock_lms.append(obj)

                landmarks = get_landmarks(mock_lms)
                if args.verbose and landmarks is not None:
                    print(f"Tasks FaceLandmarker: landmarks_shape={landmarks.shape}")

        # initialize variables for downstream display/logic in case no landmarks are found
        ear = None
        tired = False
        perclos_score = 0.0
        gaze = None
        frame_det = None
        roll = None
        pitch = None
        yaw = None
        asleep = False
        looking_away = False
        distracted = False
        mouth_ratio = None
        yawn_count = 0
        yawn_freq = 0.0
        gaze_angle = None
        gd_state = "Front"
        soa_state = "Attentive"

        if landmarks is not None:
            # shows the eye keypoints (can be commented)
            Eye_det.show_eye_keypoints(
                color_frame=frame, landmarks=landmarks, frame_size=frame_size
            )

            # compute the EAR score of the eyes
            ear = Eye_det.get_EAR(landmarks=landmarks)

            # compute the *rolling* PERCLOS score and state of tiredness
            tired, perclos_score = Scorer.get_rolling_PERCLOS(t_now, ear)

            # compute the Gaze Score
            gaze = Eye_det.get_Gaze_Score(
                frame=gray, landmarks=landmarks, frame_size=frame_size
            )

            # compute the head pose
            frame_det, roll, pitch, yaw = Head_pose.get_pose(
                frame=frame, landmarks=landmarks, frame_size=frame_size
            )

            # evaluate the scores for EAR, GAZE and HEAD POSE
            asleep, looking_away, distracted = Scorer.eval_scores(
                t_now=t_now,
                ear_score=ear,
                gaze_score=gaze,
                head_roll=roll,
                head_pitch=pitch,
                head_yaw=yaw,
            )

            # compute new cues
            mouth_ratio = Eye_det.get_mouth_ratio(landmarks=landmarks)
            yawn_count, yawn_freq = Scorer.update_yawn(t_now=t_now, mouth_ratio=mouth_ratio)
            gaze_angle = Eye_det.get_EGD_angle(landmarks=landmarks)
            flush_ratio = Eye_det.get_facial_flushing_ratio(frame=frame, landmarks=landmarks, frame_size=frame_size)

            drunk_score, drunk_status, drunk_metrics = Scorer.update_drunk_metrics(
                t_now=t_now,
                ear_score=ear,
                theta=gaze_angle,
                roll=roll,
                pitch=pitch,
                yaw=yaw,
                flush_ratio=flush_ratio,
            )

            # evaluate unified attention status
            soa_state, gd_state, gaze_angle = Scorer.eval_attention_status(
                t_now=t_now,
                perclos_score=perclos_score,
                YF=yawn_freq,
                yaw=yaw,
                theta=gaze_angle,
                drunk_score=drunk_score,
            )

            if args.verbose:
                print(
                    f"EAR={ear:.3f} | Gaze={gaze:.3f} | PERCLOS={perclos_score:.3f} | "
                    f"Asleep={asleep} | Tired={tired} | LookingAway={looking_away} | Distracted={distracted} | "
                    f"MouthRatio={mouth_ratio if mouth_ratio is not None else 0.0:.3f} | YF={yawn_freq:.2f} | "
                    f"GazeAngle={gaze_angle if gaze_angle is not None else 0.0:.1f} | GD={gd_state} | SoA={soa_state} | "
                    f"DrunkScore={drunk_score:.2f} ({drunk_status})"
                )


        # if the head pose estimation is successful, show the results
        if frame_det is not None:
            frame = frame_det

        # show the real-time EAR score
        if ear is not None:
            cv2.putText(
                frame,
                "EAR:" + str(round(ear, 3)),
                (10, 50),
                cv2.FONT_HERSHEY_PLAIN,
                2,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        # show the real-time Gaze Score
        if gaze is not None:
            cv2.putText(
                frame,
                "Gaze Score:" + str(round(gaze, 3)),
                (10, 80),
                cv2.FONT_HERSHEY_PLAIN,
                2,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        # show the real-time PERCLOS score
        cv2.putText(
            frame,
            "PERCLOS:" + str(round(perclos_score, 3)),
            (10, 110),
            cv2.FONT_HERSHEY_PLAIN,
            2,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        # show real-time mouth ratio and yawning frequency
        if mouth_ratio is not None:
            cv2.putText(
                frame,
                "Mouth Ratio:" + str(round(mouth_ratio, 3)),
                (10, 140),
                cv2.FONT_HERSHEY_PLAIN,
                2,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        cv2.putText(
            frame,
            "Yawn Freq:" + str(round(yawn_freq, 2)),
            (10, 170),
            cv2.FONT_HERSHEY_PLAIN,
            2,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        # show real-time gaze angle and direction
        if gaze_angle is not None:
            cv2.putText(
                frame,
                "Gaze Angle:" + str(round(gaze_angle, 1)),
                (10, 200),
                cv2.FONT_HERSHEY_PLAIN,
                2,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        cv2.putText(
            frame,
            "Gaze Dir:" + str(gd_state),
            (10, 230),
            cv2.FONT_HERSHEY_PLAIN,
            2,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        # show Status of Attention (SoA)
        soa_colors = {
            "Attentive": (0, 255, 0),      # Green
            "Fatigue": (0, 165, 255),      # Orange/Yellow-orange
            "Distracted": (255, 0, 255),   # Magenta
            "Drowsy": (0, 0, 255),         # Red
            "Intoxicated": (0, 0, 255)     # Red
        }
        color = soa_colors.get(soa_state, (255, 255, 255))
        cv2.putText(
            frame,
            "STATUS: " + soa_state,
            (10, 270),
            cv2.FONT_HERSHEY_DUPLEX,
            1.2,
            color,
            2,
            cv2.LINE_AA,
        )


        if roll is not None:
            cv2.putText(
                frame,
                "roll:" + str(roll.round(1)[0]),
                (450, 40),
                cv2.FONT_HERSHEY_PLAIN,
                1.5,
                (255, 0, 255),
                1,
                cv2.LINE_AA,
            )
        if pitch is not None:
            cv2.putText(
                frame,
                "pitch:" + str(pitch.round(1)[0]),
                (450, 70),
                cv2.FONT_HERSHEY_PLAIN,
                1.5,
                (255, 0, 255),
                1,
                cv2.LINE_AA,
            )
        if yaw is not None:
            cv2.putText(
                frame,
                "yaw:" + str(yaw.round(1)[0]),
                (450, 100),
                cv2.FONT_HERSHEY_PLAIN,
                1.5,
                (255, 0, 255),
                1,
                cv2.LINE_AA,
            )

        # if the driver is tired, show and alert on screen
        if tired:
            cv2.putText(
                frame,
                "TIRED!",
                (10, 310),
                cv2.FONT_HERSHEY_PLAIN,
                1,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )

        # if the state of attention of the driver is not normal, show an alert on screen
        if asleep:
            cv2.putText(
                frame,
                "ASLEEP!",
                (10, 330),
                cv2.FONT_HERSHEY_PLAIN,
                1,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )
        if looking_away:
            cv2.putText(
                frame,
                "LOOKING AWAY!",
                (10, 350),
                cv2.FONT_HERSHEY_PLAIN,
                1,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )
        if distracted:
            cv2.putText(
                frame,
                "DISTRACTED!",
                (10, 370),
                cv2.FONT_HERSHEY_PLAIN,
                1,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )


        # stop the tick counter for computing the processing time for each frame
        e2 = cv2.getTickCount()
        # processign time in milliseconds
        proc_time_frame_ms = ((e2 - e1) / cv2.getTickFrequency()) * 1000
        # print fps and processing time per frame on screen
        if args.show_fps:
            cv2.putText(
                frame,
                "FPS:" + str(round(fps)),
                (10, 400),
                cv2.FONT_HERSHEY_PLAIN,
                2,
                (255, 0, 255),
                1,
            )
        if args.show_proc_time:
            cv2.putText(
                frame,
                "PROC. TIME FRAME:" + str(round(proc_time_frame_ms, 0)) + "ms",
                (10, 430),
                cv2.FONT_HERSHEY_PLAIN,
                2,
                (255, 0, 255),
                1,
            )

        # show the frame on screen
        cv2.imshow("Press 'q' to terminate", frame)

        # if the key "q" is pressed on the keyboard, the program is terminated
        if cv2.waitKey(20) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    return


if __name__ == "__main__":
    main()
