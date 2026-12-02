import cv2
import numpy as np
from numpy import linalg as LA
from utils import resize


class EyeDetector:
    def __init__(self, show_processing: bool = False):
        """
        Eye dector class that contains various method for eye aperture rate estimation and gaze score estimation

        Parameters
        ----------
        show_processing: bool
            If set to True, shows frame images during the processing in some steps (default is False)

        Methods
        ----------
        - show_eye_keypoints: shows eye keypoints in the frame/image
        - get_EAR: computes EAR average score for the two eyes of the face
        - get_Gaze_Score: computes the Gaze_Score (normalized euclidean distance between center of eye and pupil)
            of the eyes of the face
        """

        self.show_processing = show_processing
        # Eye landmarks numbers constants
        self.EYES_LMS_NUMS = [33, 133, 160, 144, 158, 153, 362, 263, 385, 380, 387, 373]
        self.LEFT_IRIS_NUM = 468
        self.RIGHT_IRIS_NUM = 473

    @staticmethod
    def _calc_EAR_eye(eye_pts):
        """
        Computer the EAR score for a single eyes given it's keypoints
        :param eye_pts: numpy array of shape (6,2) containing the keypoints of an eye
        :return: ear_eye
            EAR of the eye
        """
        ear_eye = (
            LA.norm(eye_pts[2] - eye_pts[3]) + LA.norm(eye_pts[4] - eye_pts[5])
        ) / (2 * LA.norm(eye_pts[0] - eye_pts[1]))
        """
        EAR is computed as the mean of two measures of eye opening (see mediapipe face keypoints for the eye)
        divided by the eye lenght
        """
        return ear_eye

    def show_eye_keypoints(self, color_frame, landmarks, frame_size):
        """
        Shows eyes keypoints found in the face, drawing red circles in their position in the frame/image

        Parameters
        ----------
        color_frame: numpy array
            Frame/image in which the eyes keypoints are found
        landmarks: landmarks: numpy array
            List of 478 mediapipe keypoints of the face
        """

        cv2.circle(
            color_frame,
            (landmarks[self.LEFT_IRIS_NUM, :2] * frame_size).astype(np.uint32),
            3,
            (255, 255, 255),
            cv2.FILLED,
        )
        cv2.circle(
            color_frame,
            (landmarks[self.RIGHT_IRIS_NUM, :2] * frame_size).astype(np.uint32),
            3,
            (255, 255, 255),
            cv2.FILLED,
        )

        for n in self.EYES_LMS_NUMS:
            x = int(landmarks[n, 0] * frame_size[0])
            y = int(landmarks[n, 1] * frame_size[1])
            cv2.circle(color_frame, (x, y), 1, (0, 0, 255), -1)
        return

    def get_EAR(self, landmarks):
        """
        Computes the average eye aperture rate of the face

        Parameters
        ----------
        landmarks: landmarks: numpy array
            List of 478 mediapipe keypoints of the face

        Returns
        --------
        ear_score: float
            EAR average score between the two eyes
            The EAR or Eye Aspect Ratio is computed as the eye opennes divided by the eye lenght
            Each eye has his scores and the two scores are averaged
        """

        # numpy array for storing the keypoints positions of the left and right eyes
        eye_pts_l = np.zeros(shape=(6, 2))
        eye_pts_r = eye_pts_l.copy()

        # get the face mesh keypoints
        for i in range(len(self.EYES_LMS_NUMS) // 2):
            # array of x,y coordinates for the left eye reference point
            eye_pts_l[i] = landmarks[self.EYES_LMS_NUMS[i], :2]
            # array of x,y coordinates for the right eye reference point
            eye_pts_r[i] = landmarks[self.EYES_LMS_NUMS[i + 6], :2]

        # computing the left eye EAR score
        ear_left = self._calc_EAR_eye(eye_pts_l)
        # computing the right eye EAR score
        ear_right = self._calc_EAR_eye(eye_pts_r)

        # computing the average EAR score
        ear_avg = (ear_left + ear_right) / 2

        return ear_avg

    @staticmethod
    def _calc_1eye_score(landmarks, eye_lms_nums, eye_iris_num, frame_size, frame):
        """Gets each eye score and its picture."""
        iris = landmarks[eye_iris_num, :2]

        eye_x_min = landmarks[eye_lms_nums, 0].min()
        eye_y_min = landmarks[eye_lms_nums, 1].min()
        eye_x_max = landmarks[eye_lms_nums, 0].max()
        eye_y_max = landmarks[eye_lms_nums, 1].max()

        eye_center = np.array(
            ((eye_x_min + eye_x_max) / 2, (eye_y_min + eye_y_max) / 2)
        )

        eye_gaze_score = LA.norm(iris - eye_center) / eye_center[0]

        eye_x_min_frame = int(eye_x_min * frame_size[0])
        eye_y_min_frame = int(eye_y_min * frame_size[1])
        eye_x_max_frame = int(eye_x_max * frame_size[0])
        eye_y_max_frame = int(eye_y_max * frame_size[1])

        eye = frame[eye_y_min_frame:eye_y_max_frame, eye_x_min_frame:eye_x_max_frame]

        return eye_gaze_score, eye

    def get_Gaze_Score(self, frame, landmarks, frame_size):
        """
        Computes the average Gaze Score for the eyes
        The Gaze Score is the mean of the l2 norm (euclidean distance) between the center point of the Eye ROI
        (eye bounding box) and the center of the eye-pupil

        Parameters
        ----------
        frame: numpy array
            Frame/image in which the eyes keypoints are found
        landmarks: numpy array
            List of 478 face mesh keypoints of the face

        Returns
        --------
        avg_gaze_score: float
            If successful, returns the float gaze score
            If unsuccessful, returns None

        """

        left_gaze_score, left_eye = self._calc_1eye_score(
            landmarks, self.EYES_LMS_NUMS[:6], self.LEFT_IRIS_NUM, frame_size, frame
        )
        right_gaze_score, right_eye = self._calc_1eye_score(
            landmarks, self.EYES_LMS_NUMS[6:], self.RIGHT_IRIS_NUM, frame_size, frame
        )

        # if show_processing is True, shows the eyes ROI
        # TODO: show iris and distance from the center of the eye

        # computes the average gaze score for the 2 eyes
        avg_gaze_score = (left_gaze_score + right_gaze_score) / 2

        if self.show_processing and (left_eye is not None) and (right_eye is not None):
            left_eye = resize(left_eye, 1000)
            right_eye = resize(right_eye, 1000)
            cv2.imshow("left eye", left_eye)
            cv2.imshow("right eye", right_eye)

        return avg_gaze_score

    def get_mouth_ratio(self, landmarks):
        """
        Compute the mouth ratio (RM) as the ratio of vertical height to horizontal width.
        HM = distance(upper_lip_inner_center, lower_lip_inner_center)
        WM = distance(left_corner, right_corner)
        RM = HM / WM
        """
        # Upper lip inner center: 13
        # Lower lip inner center: 14
        # Left corner: 61
        # Right corner: 291
        upper_lip = landmarks[13, :2]
        lower_lip = landmarks[14, :2]
        left_corner = landmarks[61, :2]
        right_corner = landmarks[291, :2]

        hm = LA.norm(upper_lip - lower_lip)
        wm = LA.norm(left_corner - right_corner)

        if wm > 0:
            return hm / wm
        return 0.0

    def get_EGD_angle(self, landmarks):
        """
        Calculate the horizontal gaze angle (theta) in degrees based on the iris displacement.
        """
        # Left eye landmarks (corners and irises)
        left_eye_pts = landmarks[self.EYES_LMS_NUMS[:6], :2]
        left_center = np.mean(left_eye_pts, axis=0)
        left_width = np.max(left_eye_pts[:, 0]) - np.min(left_eye_pts[:, 0])
        left_iris = landmarks[self.LEFT_IRIS_NUM, :2]

        if left_width > 0:
            left_offset = (left_iris[0] - left_center[0]) / left_width
        else:
            left_offset = 0.0

        # Right eye landmarks
        right_eye_pts = landmarks[self.EYES_LMS_NUMS[6:], :2]
        right_center = np.mean(right_eye_pts, axis=0)
        right_width = np.max(right_eye_pts[:, 0]) - np.min(right_eye_pts[:, 0])
        right_iris = landmarks[self.RIGHT_IRIS_NUM, :2]

        if right_width > 0:
            right_offset = (right_iris[0] - right_center[0]) / right_width
        else:
            right_offset = 0.0

        avg_offset = (left_offset + right_offset) / 2
        # Map average offset to angle in degrees using arcsin.
        theta = np.arcsin(np.clip(2 * avg_offset, -1.0, 1.0)) * 180.0 / np.pi
        return theta

    def get_facial_flushing_ratio(self, frame, landmarks, frame_size):
        """
        Extract cheek skin ROIs using MediaPipe landmarks and compute the relative redness chromaticity ratio.
        Higher values indicate peripheral vasodilation / facial flushing (alcohol erythema).
        """
        if frame is None or landmarks is None or frame_size is None:
            return 0.33

        # MediaPipe cheek and nasal landmark indices
        # Left cheek: 116, 117, 118, 50
        # Right cheek: 345, 346, 347, 280
        cheek_indices = [116, 117, 118, 50, 345, 346, 347, 280, 205, 425]
        
        w, h = frame_size
        xs = (landmarks[cheek_indices, 0] * w).astype(np.int32)
        ys = (landmarks[cheek_indices, 1] * h).astype(np.int32)

        x_min, x_max = max(0, np.min(xs)), min(w, np.max(xs))
        y_min, y_max = max(0, np.min(ys)), min(h, np.max(ys))

        if x_max <= x_min or y_max <= y_min:
            return 0.33

        roi = frame[y_min:y_max, x_min:x_max]
        if roi.size == 0:
            return 0.33

        # BGR channels
        b_mean = np.mean(roi[:, :, 0])
        g_mean = np.mean(roi[:, :, 1])
        r_mean = np.mean(roi[:, :, 2])

        total = r_mean + g_mean + b_mean + 1e-5
        redness_ratio = r_mean / total
        return float(redness_ratio)


