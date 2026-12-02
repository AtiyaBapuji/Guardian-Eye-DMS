import time
import numpy as np


class AttentionScorer:
    """
    Attention Scorer class that contains methods for estimating EAR, Gaze_Score, PERCLOS and Head Pose over time,
    with the given thresholds (time thresholds and value thresholds)

    Methods
    ----------
    - eval_scores: used to evaluate the driver's state of attention
    - get_PERCLOS: specifically used to evaluate the driver sleepiness
    """

    def __init__(
        self,
        t_now,
        ear_thresh,
        gaze_thresh,
        perclos_thresh=0.2,
        perclos_time_period=30.0,
        roll_thresh=60,
        pitch_thresh=20,
        yaw_thresh=30,
        ear_time_thresh=4.0,
        gaze_time_thresh=2.0,
        pose_time_thresh=4.0,
        decay_factor=0.9,
        verbose=False,
        yawn_thresh=0.5,
        yawn_time_thresh=3.0,
        yawn_window=60.0,
        distraction_time_thresh=2.0,
    ):
        """
        Initialize the AttentionScorer object with the given thresholds and parameters.
        """

        # Thresholds and configuration
        self.ear_thresh = ear_thresh
        self.gaze_thresh = gaze_thresh
        self.perclos_thresh = perclos_thresh
        self.roll_thresh = roll_thresh
        self.pitch_thresh = pitch_thresh
        self.yaw_thresh = yaw_thresh
        self.ear_time_thresh = ear_time_thresh
        self.gaze_time_thresh = gaze_time_thresh
        self.pose_time_thresh = pose_time_thresh
        self.decay_factor = decay_factor
        self.verbose = verbose

        # Yawn parameters
        self.yawn_thresh = yawn_thresh
        self.yawn_time_thresh = yawn_time_thresh
        self.yawn_window = yawn_window
        self.distraction_time_thresh = distraction_time_thresh

        # Initialize timers for smoothing the metrics
        self.last_eval_time = t_now
        self.closure_time = 0.0
        self.not_look_ahead_time = 0.0
        self.distracted_time = 0.0

        # Unified distraction timer and yawn counters
        self.distraction_time_unified = 0.0
        self.yawn_consecutive_time = 0.0
        self.yawn_registered = False
        self.yawn_timestamps = []

        # PERCLOS parameters
        self.PERCLOS_TIME_PERIOD = perclos_time_period
        self.timestamps = np.empty((0,), dtype=np.float64)
        self.closed_flags = np.empty((0,), dtype=bool)
        self.eye_closure_counter = 0
        self.prev_time = t_now

        # Drunk / Alcohol Impairment Detection parameters and buffers
        self.drunk_thresh = 0.60
        self.drunk_window = 5.0  # rolling window in seconds
        self.gaze_history = []   # (timestamp, theta)
        self.pose_history = []   # (timestamp, roll, pitch, yaw)
        self.ear_history = []    # (timestamp, ear)
        self.flush_history = []  # (timestamp, flush_ratio)
        self.flush_baseline = None
        self.blink_start_time = None


    def _update_metric(self, metric_value, condition, elapsed):
        """
        Update a given metric timer based on the condition.

        If the condition is True, accumulate the elapsed time.
        Otherwise, apply exponential decay to the metric value.

        Parameters
        ----------
        metric_value : float
            The current accumulated value of the metric.
        condition : bool
            True if the current measurement should accumulate more time.
        elapsed : float
            Time elapsed since the last update.

        Returns
        -------
        float
            The updated metric value.
        """
        if condition:
            return metric_value + elapsed
        else:
            return metric_value * self.decay_factor

    def eval_scores(
        self, t_now, ear_score, gaze_score, head_roll, head_pitch, head_yaw
    ):
        """
        Evaluate the driver's state of attention using smoothed metrics.

        Instead of instantly resetting timers when conditions are not met,
        each timer is updated with accumulated elapsed time when active or decayed otherwise.

        Parameters
        ----------
        t_now : float or int
            The current time in seconds.
        ear_score : float
            The Eye Aspect Ratio (EAR) score.
        gaze_score : float
            The gaze score.
        head_roll : float
            The roll angle of the head.
        head_pitch : float
            The pitch angle of the head.
        head_yaw : float
            The yaw angle of the head.

        Returns
        -------
        asleep : bool
            True if the accumulated closure time exceeds the EAR threshold.
        looking_away : bool
            True if the accumulated gaze timer exceeds its threshold.
        distracted : bool
            True if the accumulated head pose timer exceeds its threshold.
        """
        # Calculate the time elapsed since the last evaluation
        elapsed = t_now - self.last_eval_time
        self.last_eval_time = t_now

        # Update the eye closure metric
        self.closure_time = self._update_metric(
            self.closure_time,
            (ear_score is not None and ear_score <= self.ear_thresh),
            elapsed,
        )

        # Update the gaze metric
        self.not_look_ahead_time = self._update_metric(
            self.not_look_ahead_time,
            (gaze_score is not None and gaze_score > self.gaze_thresh),
            elapsed,
        )

        # Update the head pose metric: check if any head angle exceeds its threshold
        head_condition = (
            (head_roll is not None and abs(head_roll) > self.roll_thresh)
            or (head_pitch is not None and abs(head_pitch) > self.pitch_thresh)
            or (head_yaw is not None and abs(head_yaw) > self.yaw_thresh)
        )
        self.distracted_time = self._update_metric(
            self.distracted_time, head_condition, elapsed
        )

        # Determine driver state based on thresholds
        asleep = self.closure_time >= self.ear_time_thresh
        looking_away = self.not_look_ahead_time >= self.gaze_time_thresh
        distracted = self.distracted_time >= self.pose_time_thresh

        if self.verbose:
            print(
                f"Closure Time: {self.closure_time:.2f}s | "
                f"Not Look Ahead Time: {self.not_look_ahead_time:.2f}s | "
                f"Distracted Time: {self.distracted_time:.2f}s"
            )

        return asleep, looking_away, distracted

    # NOTE: This method uses a fixed window for the PERCLOS score - that is it resets every X seconds and don't consider the last X seconds as a rolling window!
    def get_PERCLOS(self, t_now, fps, ear_score):
        """
        Compute the PERCLOS (Percentage of Eye Closure) score over a given time period.

        Parameters
        ----------
        t_now: float or int
            The current time in seconds.

        fps: int
            The frames per second of the video.

        ear_score: float
            EAR (Eye Aspect Ratio) score obtained from the driver eye aperture.

        Returns
        -------
        tired: bool
            Indicates if the driver is tired or not.

        perclos_score: float
            The PERCLOS score over a minute.
        """

        delta = t_now - self.prev_time  # set delta timer
        tired = False  # set default value for the tired state of the driver

        all_frames_numbers_in_perclos_duration = int(self.PERCLOS_TIME_PERIOD * fps)

        # if the ear_score is lower or equal than the threshold, increase the eye_closure_counter
        if (ear_score is not None) and (ear_score <= self.ear_thresh):
            self.eye_closure_counter += 1

        # compute the PERCLOS over a given time period
        perclos_score = (
            self.eye_closure_counter
        ) / all_frames_numbers_in_perclos_duration

        if (
            perclos_score >= self.perclos_thresh
        ):  # if the PERCLOS score is higher than a threshold, tired = True
            tired = True

        if (
            delta >= self.PERCLOS_TIME_PERIOD
        ):  # at every end of the given time period, reset the counter and the timer
            self.eye_closure_counter = 0
            self.prev_time = t_now

        return tired, perclos_score

    def get_rolling_PERCLOS(self, t_now, ear_score):
        """
        Compute the rolling PERCLOS score using NumPy vectorized operations.

        Parameters
        ----------
        t_now : float or int
            The current time in seconds.
        ear_score : float
            The EAR (Eye Aspect Ratio) score for the current frame.

        Returns
        -------
        tired : bool
            Indicates if the driver is tired based on the PERCLOS score.
        perclos_score : float
            The rolling PERCLOS score calculated over the defined time period.
        """
        # Determine if the current frame indicates closed eyes
        eye_closed = (ear_score is not None) and (ear_score <= self.ear_thresh)

        # Append new values to the NumPy arrays. (np.concatenate creates new arrays.)
        self.timestamps = np.concatenate((self.timestamps, [t_now]))
        self.closed_flags = np.concatenate((self.closed_flags, [eye_closed]))

        # Create a boolean mask of entries within the rolling window.
        valid_mask = self.timestamps >= (t_now - self.PERCLOS_TIME_PERIOD)
        self.timestamps = self.timestamps[valid_mask]
        self.closed_flags = self.closed_flags[valid_mask]

        total_frames = self.timestamps.size
        if total_frames > 0:
            perclos_score = np.sum(self.closed_flags) / total_frames
        else:
            perclos_score = 0.0

        tired = perclos_score >= self.perclos_thresh
        return tired, perclos_score

    def update_yawn(self, t_now, mouth_ratio):
        """
        Track yawning events and return yawn count YN and yawning frequency YF (yawns/minute).
        """
        if mouth_ratio > self.yawn_thresh:
            if self.yawn_consecutive_time == 0.0:
                self.yawn_consecutive_time = t_now
            else:
                duration = t_now - self.yawn_consecutive_time
                if duration >= self.yawn_time_thresh and not self.yawn_registered:
                    self.yawn_timestamps.append(t_now)
                    self.yawn_registered = True
        else:
            self.yawn_consecutive_time = 0.0
            self.yawn_registered = False

        # Keep only timestamps within the rolling window
        self.yawn_timestamps = [t for t in self.yawn_timestamps if t >= t_now - self.yawn_window]

        YN = len(self.yawn_timestamps)
        YF = YN * (60.0 / self.yawn_window)

        return YN, YF

    def update_drunk_metrics(self, t_now, ear_score, theta, roll, pitch, yaw, flush_ratio=0.33):
        """
        Track rolling multi-biomarkers for alcohol impairment:
        1. HGN Jitter (Standard deviation of eye gaze angle theta, with baseline deadzone)
        2. Head Sway Instability (Combined std dev of roll, pitch, yaw, with baseline deadzone)
        3. Blink Kinetics (Sluggish eye closure duration, active only during blinks)
        4. Facial Flushing Index (Relative redness increase above dynamic personal baseline)

        Returns:
            drunk_score (float): Alcohol Impairment Index between 0.0 and 1.0
            drunk_status (str): "Sober", "Impaired", or "Intoxicated"
            metrics (dict): sub-scores for UI breakdown
        """
        cutoff = t_now - self.drunk_window

        if theta is not None:
            val_theta = float(theta[0]) if isinstance(theta, (np.ndarray, list)) else float(theta)
            self.gaze_history.append((t_now, val_theta))
        self.gaze_history = [(t, v) for t, v in self.gaze_history if t >= cutoff]

        val_roll = float(roll[0]) if isinstance(roll, (np.ndarray, list)) else (float(roll) if roll is not None else 0.0)
        val_pitch = float(pitch[0]) if isinstance(pitch, (np.ndarray, list)) else (float(pitch) if pitch is not None else 0.0)
        val_yaw = float(yaw[0]) if isinstance(yaw, (np.ndarray, list)) else (float(yaw) if yaw is not None else 0.0)
        self.pose_history.append((t_now, val_roll, val_pitch, val_yaw))
        self.pose_history = [(t, r, p, y) for t, r, p, y in self.pose_history if t >= cutoff]

        if ear_score is not None:
            self.ear_history.append((t_now, float(ear_score)))
        self.ear_history = [(t, e) for t, e in self.ear_history if t >= cutoff]

        if flush_ratio is not None and flush_ratio > 0.0:
            val_flush = float(flush_ratio)
            self.flush_history.append((t_now, val_flush))
            if self.flush_baseline is None:
                self.flush_baseline = val_flush
            else:
                # Slowly adapt baseline skin redness
                self.flush_baseline = 0.995 * self.flush_baseline + 0.005 * val_flush
        self.flush_history = [(t, f) for t, f in self.flush_history if t >= cutoff]

        # 1. HGN Score (Jitter in lateral gaze angle theta with deadzone of 3.0 deg)
        thetas = [v for _, v in self.gaze_history]
        if len(thetas) >= 5:
            diffs = np.diff(thetas)
            hgn_jitter = float(np.std(diffs))
        else:
            hgn_jitter = 0.0
        # Normal gaze shifts sit around < 3.0 degrees std. Impaired nystagmus is high frequency jitter >= 3.0
        hgn_score = float(np.clip((hgn_jitter - 3.0) / 5.0, 0.0, 1.0))

        # 2. Head Sway Score (Standard deviation of head pose with deadzone of 3.5 deg)
        if len(self.pose_history) >= 5:
            rolls = [r for _, r, _, _ in self.pose_history]
            pitches = [p for _, _, p, _ in self.pose_history]
            yaws = [y for _, _, _, y in self.pose_history]
            sway_val = float(np.sqrt(np.std(rolls)**2 + np.std(pitches)**2 + np.std(yaws)**2))
        else:
            sway_val = 0.0
        # Normal head resting/breathing motion is < 3.5 deg. Alcohol motor ataxia causes sway > 3.5 deg
        sway_score = float(np.clip((sway_val - 3.5) / 6.0, 0.0, 1.0))

        # 3. Blink Kinetics Score (Sluggish EAR transition during active blinks)
        # Normal open eyes (ear >= 0.22) yield 0 sluggish score
        blink_score = 0.0
        if ear_score is not None:
            if ear_score < self.ear_thresh:
                if self.blink_start_time is None:
                    self.blink_start_time = t_now
                else:
                    duration = t_now - self.blink_start_time
                    if duration > 0.40:
                        blink_score = float(np.clip((duration - 0.40) / 0.80, 0.0, 1.0))
            else:
                self.blink_start_time = None

        # 4. Facial Flushing Score (Relative increase over personal baseline)
        if len(self.flush_history) >= 1 and self.flush_baseline is not None:
            avg_flush = float(np.mean([f for _, f in self.flush_history]))
            flush_diff = max(0.0, avg_flush - self.flush_baseline)
            flush_score = float(np.clip(flush_diff / 0.08, 0.0, 1.0))
        else:
            flush_score = 0.0

        # Weighted Alcohol Impairment Index (AII)
        drunk_score = 0.45 * hgn_score + 0.35 * sway_score + 0.10 * blink_score + 0.10 * flush_score
        drunk_score = float(np.clip(drunk_score, 0.0, 1.0))

        if drunk_score >= self.drunk_thresh:
            drunk_status = "Intoxicated"
        elif drunk_score >= 0.35:
            drunk_status = "Impaired"
        else:
            drunk_status = "Sober"

        metrics = {
            "hgn_score": round(hgn_score, 3),
            "sway_score": round(sway_score, 3),
            "blink_score": round(blink_score, 3),
            "flush_score": round(flush_score, 3),
            "hgn_jitter": round(hgn_jitter, 3),
            "sway_val": round(sway_val, 3),
        }

        return drunk_score, drunk_status, metrics


    def eval_attention_status(self, t_now, perclos_score, YF, yaw, theta, drunk_score=0.0):
        """
        Evaluate the driver's attention status (SoA) according to the paper rules.
        Includes Intoxicated check if drunk_score >= drunk_thresh.
        """
        if not hasattr(self, 'last_attention_eval_time'):
            self.last_attention_eval_time = t_now

        elapsed = t_now - self.last_attention_eval_time
        self.last_attention_eval_time = t_now

        # 1. Face Direction (FD)
        FD = "Front"
        if yaw is not None:
            val_yaw = yaw[0] if isinstance(yaw, (np.ndarray, list)) else yaw
            if val_yaw > 30.0:
                FD = "Left"
            elif val_yaw < -30.0:
                FD = "Right"

        # 2. Eye Gaze Direction (EGD)
        EGD = "Front"
        if theta is not None:
            if theta > 8.0:
                EGD = "Left"
            elif theta < -8.0:
                EGD = "Right"

        # 3. Gaze Direction (GD) composition
        if theta is None:
            GD = FD
        else:
            GD = FD if FD != "Front" else EGD

        # Update unified distraction timer
        if GD in ["Left", "Right"]:
            self.distraction_time_unified += elapsed
        else:
            self.distraction_time_unified *= self.decay_factor

        # 4. Status of Attention (SoA) classification
        if drunk_score >= self.drunk_thresh:
            SoA = "Intoxicated"
        elif perclos_score >= 0.125:
            SoA = "Drowsy"
        elif YF > 1.0 or (0.048 <= perclos_score < 0.125):
            SoA = "Fatigue"
        elif self.distraction_time_unified >= self.distraction_time_thresh:
            SoA = "Distracted"
        else:
            SoA = "Attentive"

        return SoA, GD, theta


