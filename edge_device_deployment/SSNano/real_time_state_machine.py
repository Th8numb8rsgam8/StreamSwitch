import time
from collections import deque
import numpy as np

class SSNanoStateMachine:

    def __init__(
        self, 
        high_threshold=0.610, 
        low_threshold=0.290, 
        transition_threshold=0.3,
        min_transition_frames=1,
        window_size=6, 
        min_time_in_state=3.0,
        alpha=0.5):

        w_exp = np.exp(alpha * np.arange(window_size))
        self._weights = w_exp / w_exp.sum()
        self._high_threshold = high_threshold
        self._low_threshold = low_threshold
        self._transition_threshold = transition_threshold
        self._min_transition_frames = min_transition_frames
        self._ad_buffer = deque(maxlen=window_size)
        self._transition_buffer = deque(maxlen=window_size)
        # self._prev_state = "CONTENT"
        self._state = "CONTENT"
        
        # Guard against rapid flickering on ambiguous bumpers
        self._min_time_in_state = min_time_in_state
        self._last_state_change_time = 0.0
        self._first_stride = True

    @property
    def current_state(self):
        return self._state

    def process_stride(self, model_probs):

        """
        model_probs: [P(Content), P(Ad), P(Transition)]
        stride_time: current timestamp in seconds
        """

        if self._first_stride:
            self._last_state_change_time = time.perf_counter()
            self._first_stride = False

        content_prob, ad_prob, transition_prob = model_probs
        self._ad_buffer.append(float(ad_prob))
        self._transition_buffer.append(float(transition_prob))

        # make sure buffer is full first
        if len(self._ad_buffer) == self._ad_buffer.maxlen:

            current_time = time.perf_counter()
            time_in_current_state = current_time - self._last_state_change_time

            if time_in_current_state >= self._min_time_in_state:

                is_ad = np.greater(self._ad_buffer, self._high_threshold)
                is_content = np.less(self._ad_buffer, self._low_threshold)
                in_grayzone1 = np.less_equal(self._ad_buffer, self._high_threshold)
                in_grayzone2 = np.greater_equal(self._ad_buffer, self._low_threshold)
                in_grayzone = in_grayzone1 & in_grayzone2

                ad_weight = np.sum(is_ad * self._weights)
                content_weight = np.sum(is_content * self._weights)
                grayzone_weight = np.sum(in_grayzone * self._weights)

                if ad_weight > content_weight:
                    if ad_weight > grayzone_weight:
                        if self._state != "AD": # state changed
                            self._last_state_change_time = current_time
                            self._state = "AD"
                    else: # ad_weight <= grayzone_weight
                        num_transition_frames = np.greater(
                            self._transition_buffer, 
                            self._transition_threshold).sum()
                        if num_transition_frames >= self._min_transition_frames: 
                            if self._state != "AD": # state changed
                                self._last_state_change_time = current_time
                                self._state = "AD"

                elif ad_weight < content_weight:
                    if content_weight > grayzone_weight:
                        if self._state != "CONTENT": # state changed
                            self._last_state_change_time = current_time
                            self._state = "CONTENT"
                    else: # content_weight <= grayzone_weight
                        num_transition_frames = np.greater(
                            self._transition_buffer, 
                            self._transition_threshold).sum()
                        if num_transition_frames >= self._min_transition_frames: 
                            if self._state != "CONTENT": # state changed
                                self._last_state_change_time = current_time
                                self._state = "CONTENT"

                else: # ad_weight == content_weight

                    if self._state != "CONTENT": # fallback to content for ambiguities
                        self._last_state_change_time = current_time
                        self._state = "CONTENT"
