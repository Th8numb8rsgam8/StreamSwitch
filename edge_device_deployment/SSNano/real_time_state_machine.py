import time
from collections import deque
import numpy as np

class ProductionAdDetector:
    def __init__(self, high_thresh=0.610, low_thresh=0.290, window_size=6, min_ad_duration_sec=3.0):
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.buffer = deque(maxlen=window_size)
        self.state = "CONTENT"
        
        # Guard against rapid flickering on ambiguous bumpers
        self.min_ad_duration = min_ad_duration_sec
        self.last_state_change_time = 0.0

    def process_stride(self, model_probs):
        """
        model_probs: [P(Content), P(Ad), P(Transition)]
        stride_time: current timestamp in seconds
        """
        current_time = time.time()
        raw_ad_prob = float(model_probs[1])
        self.buffer.append(raw_ad_prob)
        
        # Calculate soft average across rolling window
        avg_ad_prob = float(np.mean(self.buffer))
        time_in_current_state = current_time - self.last_state_change_time

        # 1. Transition: CONTENT -> AD
        if self.state == "CONTENT" and avg_ad_prob >= self.high_thresh:
            self.state = "AD"
            self.last_state_change_time = current_time

        # 2. Transition: AD -> CONTENT (Only after minimum duration guard)
        elif self.state == "AD" and avg_ad_prob < self.low_thresh:
            if time_in_current_state >= self.min_ad_duration:
                self.state = "CONTENT"
                self.last_state_change_time = current_time

        return self.state, avg_ad_prob