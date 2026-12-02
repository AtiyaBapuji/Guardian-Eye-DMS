import unittest
import numpy as np
import sys
import os

# Add parent directory to path so we can import modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from eye_detector import EyeDetector
from attention_scorer import AttentionScorer

class TestImpairmentDetection(unittest.TestCase):
    def setUp(self):
        self.eye_detector = EyeDetector()
        self.t_start = 100.0
        self.scorer = AttentionScorer(
            t_now=self.t_start,
            ear_thresh=0.2,
            gaze_thresh=0.02,
            perclos_thresh=0.125,
            yawn_thresh=0.5,
            yawn_time_thresh=3.0,
            yawn_window=10.0,
            distraction_time_thresh=2.0
        )

    def test_get_mouth_ratio(self):
        # Create mock landmarks of shape (478, 3)
        landmarks = np.zeros((478, 3))
        
        # Scenario A: Closed/Normal mouth
        # Upper lip: 13, Lower lip: 14, Left corner: 61, Right corner: 291
        landmarks[13] = [0.5, 0.60, 0.0]
        landmarks[14] = [0.5, 0.62, 0.0]  # HM = 0.02
        landmarks[61] = [0.4, 0.61, 0.0]
        landmarks[291] = [0.6, 0.61, 0.0] # WM = 0.20
        # Expected ratio: HM/WM = 0.02 / 0.20 = 0.1
        ratio = self.eye_detector.get_mouth_ratio(landmarks)
        self.assertAlmostEqual(ratio, 0.1, places=4)

        # Scenario B: Yawning (Open) mouth
        landmarks[13] = [0.5, 0.55, 0.0]
        landmarks[14] = [0.5, 0.67, 0.0]  # HM = 0.12
        # Expected ratio: HM/WM = 0.12 / 0.20 = 0.6
        ratio = self.eye_detector.get_mouth_ratio(landmarks)
        self.assertAlmostEqual(ratio, 0.6, places=4)

    def test_get_EGD_angle(self):
        # Create mock landmarks of shape (478, 3)
        landmarks = np.zeros((478, 3))

        # Setup Left Eye (EYES_LMS_NUMS[:6] = [33, 133, 160, 144, 158, 153])
        # Min X = 0.2, Max X = 0.3 -> Width = 0.1. Center X = 0.25
        landmarks[33] = [0.2, 0.3, 0.0]
        landmarks[133] = [0.3, 0.3, 0.0]
        landmarks[160] = [0.22, 0.28, 0.0]
        landmarks[144] = [0.22, 0.32, 0.0]
        landmarks[158] = [0.28, 0.28, 0.0]
        landmarks[153] = [0.28, 0.32, 0.0]

        # Setup Right Eye (EYES_LMS_NUMS[6:] = [362, 263, 385, 380, 387, 373])
        # Min X = 0.7, Max X = 0.8 -> Width = 0.1. Center X = 0.75
        landmarks[362] = [0.7, 0.3, 0.0]
        landmarks[263] = [0.8, 0.3, 0.0]
        landmarks[385] = [0.72, 0.28, 0.0]
        landmarks[380] = [0.72, 0.32, 0.0]
        landmarks[387] = [0.78, 0.28, 0.0]
        landmarks[373] = [0.78, 0.32, 0.0]

        # Scenario A: Looking straight (Irises at centers)
        landmarks[self.eye_detector.LEFT_IRIS_NUM] = [0.25, 0.3, 0.0]
        landmarks[self.eye_detector.RIGHT_IRIS_NUM] = [0.75, 0.3, 0.0]
        
        angle = self.eye_detector.get_EGD_angle(landmarks)
        self.assertAlmostEqual(angle, 0.0, places=2)

        # Scenario B: Looking Left (irises shifted screen-right / positive X direction)
        # Shift iris by +0.02 (which is 20% of eye width = 0.1)
        # avg_offset = 0.02 / 0.1 = 0.2
        # theta = arcsin(2 * 0.2) = arcsin(0.4) = ~23.57 degrees
        landmarks[self.eye_detector.LEFT_IRIS_NUM] = [0.27, 0.3, 0.0]
        landmarks[self.eye_detector.RIGHT_IRIS_NUM] = [0.77, 0.3, 0.0]
        
        angle = self.eye_detector.get_EGD_angle(landmarks)
        self.assertAlmostEqual(angle, np.arcsin(0.4) * 180 / np.pi, places=2)

    def test_update_yawn_frequency(self):
        # Initially 0 yawns
        yn, yf = self.scorer.update_yawn(100.0, 0.1)
        self.assertEqual(yn, 0)
        self.assertEqual(yf, 0.0)

        # Start a yawn at t=101.0 (open mouth ratio 0.6 > yawn_thresh 0.5)
        # Not yet registered (needs 3s)
        self.scorer.update_yawn(101.0, 0.6)
        self.scorer.update_yawn(102.0, 0.6)
        yn, yf = self.scorer.update_yawn(103.0, 0.6)
        self.assertEqual(yn, 0)

        # Reached 3.0s (104.0s - 101.0s = 3.0s)
        yn, yf = self.scorer.update_yawn(104.0, 0.6)
        self.assertEqual(yn, 1)
        # Freq = 1 * (60.0 / yawn_window 10.0) = 6.0 yawns/minute
        self.assertEqual(yf, 6.0)

        # Keep mouth open, shouldn't register another yawn
        self.scorer.update_yawn(105.0, 0.6)
        yn, yf = self.scorer.update_yawn(106.0, 0.6)
        self.assertEqual(yn, 1)

        # Close mouth
        self.scorer.update_yawn(107.0, 0.1)
        # Open mouth again at 108.0
        self.scorer.update_yawn(108.0, 0.6)
        # Reached 3s at 111.0 (111.0 - 108.0 = 3.0s)
        yn, yf = self.scorer.update_yawn(111.0, 0.6)
        self.assertEqual(yn, 2)
        self.assertEqual(yf, 12.0)

        # If time moves forward to 125.0 (older yawns at 104.0 and 111.0 fall outside window of 10s)
        yn, yf = self.scorer.update_yawn(125.0, 0.1)
        self.assertEqual(yn, 0)
        self.assertEqual(yf, 0.0)

    def test_eval_attention_status(self):
        # 1. Attentive
        soa, gd, theta = self.scorer.eval_attention_status(
            t_now=100.0, perclos_score=0.0, YF=0.0, yaw=0.0, theta=0.0
        )
        self.assertEqual(soa, "Attentive")
        self.assertEqual(gd, "Front")

        # 2. Drowsy (perclos >= 0.125)
        soa, gd, theta = self.scorer.eval_attention_status(
            t_now=101.0, perclos_score=0.13, YF=0.0, yaw=0.0, theta=0.0
        )
        self.assertEqual(soa, "Drowsy")

        # 3. Fatigue (YF > 1.0)
        soa, gd, theta = self.scorer.eval_attention_status(
            t_now=102.0, perclos_score=0.02, YF=2.0, yaw=0.0, theta=0.0
        )
        self.assertEqual(soa, "Fatigue")

        # 4. Fatigue (0.048 <= perclos < 0.125)
        soa, gd, theta = self.scorer.eval_attention_status(
            t_now=103.0, perclos_score=0.06, YF=0.0, yaw=0.0, theta=0.0
        )
        self.assertEqual(soa, "Fatigue")

        # 5. Distracted (gaze angle > 8 or yaw > 30 for 2 seconds)
        # Face yaw is 35.0 -> GD = Left.
        # Check that it triggers distraction after 2.0s
        soa, gd, theta = self.scorer.eval_attention_status(
            t_now=104.0, perclos_score=0.0, YF=0.0, yaw=35.0, theta=0.0
        )
        self.assertEqual(soa, "Attentive") # Only 1.0s elapsed (since 103.0), not yet distracted

        # 2.0s accumulated (at 105.0s, elapsed is 1.0s, total is 2.0s)
        soa, gd, theta = self.scorer.eval_attention_status(
            t_now=105.0, perclos_score=0.0, YF=0.0, yaw=35.0, theta=0.0
        )
        self.assertEqual(soa, "Distracted")
        self.assertEqual(gd, "Left")

    def test_update_drunk_metrics_sober(self):
        # Steady gaze and steady pose over time
        for t in [100.0, 101.0, 102.0, 103.0, 104.0, 105.0]:
            score, status, metrics = self.scorer.update_drunk_metrics(
                t_now=t, ear_score=0.3, theta=0.0, roll=0.0, pitch=0.0, yaw=0.0, flush_ratio=0.33
            )
        self.assertLess(score, 0.35)
        self.assertEqual(status, "Sober")

    def test_update_drunk_metrics_intoxicated(self):
        # Erratic gaze jitter (HGN) + head sway
        gaze_pattern = [0.0, 15.0, -12.0, 18.0, -15.0, 20.0, -18.0]
        sway_rolls = [0.0, 10.0, -8.0, 12.0, -10.0, 14.0, -12.0]
        sway_pitches = [0.0, 8.0, -6.0, 10.0, -8.0, 12.0, -10.0]

        for i, t in enumerate([100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0]):
            score, status, metrics = self.scorer.update_drunk_metrics(
                t_now=t,
                ear_score=0.25,
                theta=gaze_pattern[i],
                roll=sway_rolls[i],
                pitch=sway_pitches[i],
                yaw=0.0,
                flush_ratio=0.45
            )
        self.assertGreaterEqual(score, 0.60)
        self.assertEqual(status, "Intoxicated")

    def test_eval_attention_status_intoxicated(self):
        soa, gd, theta = self.scorer.eval_attention_status(
            t_now=110.0, perclos_score=0.0, YF=0.0, yaw=0.0, theta=0.0, drunk_score=0.75
        )
        self.assertEqual(soa, "Intoxicated")

    def test_facial_flushing_ratio(self):
        # Create a 100x100 RGB image with a reddish cheek block
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[:, :, 2] = 200 # High Red
        img[:, :, 1] = 50  # Low Green
        img[:, :, 0] = 50  # Low Blue

        landmarks = np.zeros((478, 3))
        for idx in [116, 117, 118, 50, 345, 346, 347, 280, 205, 425]:
            landmarks[idx] = [0.5, 0.5, 0.0]

        landmarks[116] = [0.2, 0.2, 0.0]
        landmarks[425] = [0.8, 0.8, 0.0]

        ratio = self.eye_detector.get_facial_flushing_ratio(img, landmarks, (100, 100))
        # Expected ratio: 200 / (200 + 50 + 50) = 200 / 300 = 0.666
        self.assertAlmostEqual(ratio, 0.6666, places=2)


if __name__ == "__main__":
    unittest.main()

