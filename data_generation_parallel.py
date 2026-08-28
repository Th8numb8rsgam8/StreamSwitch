import tensorflow as tf
import numpy as np
from yamnet_official import waveform_to_log_mel_spectrogram_patches, pad_waveform, Params

import pdb

class ParallelFrameGenerator:

    def __init__(
        self, 
        video_index_table,
        ragged_labels_data,
        ragged_transitions_data,
        ragged_instant_transitions_data,
        video_frame_count_table, 
        audio_frame_count_table, 
        video_channel_table,
        video_detail_table,
        sequence_length, 
        video_frames_per_audio,
        target_shape=(224, 224),
        num_classes=2):

        self._video_index_table = video_index_table
        self._ragged_labels_data = ragged_labels_data
        self._ragged_transitions_data = ragged_transitions_data
        self._ragged_instant_transitions_data = ragged_instant_transitions_data
        self._video_frame_count_table = video_frame_count_table
        self._audio_frame_count_table = audio_frame_count_table
        self._video_channel_table = video_channel_table
        self._video_detail_table = video_detail_table
        self._sequence_length = sequence_length
        self._target_shape = target_shape
        self._num_classes = num_classes

        Params.tflite_compatible = True

        self._VIDEO_FRAME_RATE = tf.cast(30 ,dtype=tf.float32)
        self._AUDIO_SAMPLE_RATE = tf.cast(16000, dtype=tf.float32)
        self._NUM_AUDIO_CHANNELS = tf.cast(2, dtype=tf.int32)
        # self._NUM_CEPSTRAL_FRAMES = tf.cast(208 , dtype=tf.int32)
        # self._NUM_CEPSTRAL_COEFFS = tf.cast(26, dtype=tf.int32)
        # self._WINDOW_LENGTH = 0.128
        # self._N_TAPS = 2048
        # self._NUM_FILTERS = 64
        # self._FMIN, self._FMAX = 50, self._AUDIO_SAMPLE_RATE / 2
        # self._GTCC_FILTERBANK = self._create_gtcc_filterbank()
        # self._MFCC_FILTERBANK = self._create_mfcc_filterbank()
        # self._win_len_precision = 5

        self._IMAGENET_MEAN = tf.constant([0.485, 0.456, 0.406], dtype=tf.float32)
        self._IMAGENET_STD  = tf.constant([0.229, 0.224, 0.225], dtype=tf.float32)

        self._YAMNET_FRAME_TIME = tf.cast(0.96, dtype=tf.float32) # seconds
        self._YAMNET_HOP_TIME = 0.48 # seconds
        self._YAMNET_SEQUENCE_TIME = self._YAMNET_FRAME_TIME + (sequence_length - 1) * self._YAMNET_HOP_TIME
        self._YAMNET_FRAME_SAMPLES = tf.cast(self._YAMNET_FRAME_TIME * self._AUDIO_SAMPLE_RATE, dtype=tf.int32)
        self._YAMNET_SEQUENCE_SAMPLES = tf.cast(self._AUDIO_SAMPLE_RATE * self._YAMNET_SEQUENCE_TIME, dtype=tf.int32)

        self._VIDEO_FRAMES_PER_AUDIO = tf.cast(video_frames_per_audio, dtype=tf.int32)
        self._VIDEO_YAMNET_SEQUENCE = tf.cast((sequence_length - 1) * video_frames_per_audio / 2  + video_frames_per_audio, dtype=tf.float32)
        self._VIDEO_FRAME_TIME = tf.cast(self._YAMNET_FRAME_TIME / tf.cast(self._VIDEO_FRAMES_PER_AUDIO, dtype=tf.float32), dtype=tf.float32)
        self._AUDIO_SAMPLES_OVERFLOW = tf.cast(tf.cast(0.5, dtype=tf.float32) * self._VIDEO_FRAME_TIME * self._AUDIO_SAMPLE_RATE, dtype=tf.int32)
        self._VIDEO_FRAME_HOP = tf.cast((self._YAMNET_FRAME_TIME * self._VIDEO_FRAME_RATE) / tf.cast(self._VIDEO_FRAMES_PER_AUDIO, dtype=tf.float32), dtype=tf.float32)

        self._TRANSITION_SHIFT = tf.constant([0.05, 1], dtype=tf.float32)
        self._MAX_AGE_IN_SEQ = tf.constant(0.2, dtype=tf.float32)
        self._CLASS_PROBABILITIES = tf.math.log([[0.35, 0.35, 0.30]])

    def get_frame(self, video_path):

        video_index = self._video_index_table.lookup(video_path)

        video_frames = tf.strings.join([video_path, "video_frames"], separator="/")
        audio_file = tf.strings.join([video_path, "audio_16khz.wav"], separator="/")
        label_file = tf.strings.join([video_path, "labels.npy"], separator="/")

        audio_binary = tf.io.read_file(audio_file)
        audio, audio_sample_rate = tf.audio.decode_wav(audio_binary)

        video_channel = self._video_channel_table.lookup(video_path)
        video_detail = self._video_detail_table.lookup(video_path)
        total_video_frames = self._video_frame_count_table.lookup(video_path)
        total_audio_frames = self._audio_frame_count_table.lookup(video_path)
        extra_audio_frames = tf.math.floormod(total_audio_frames, total_video_frames)

        padding_size = total_video_frames - extra_audio_frames
        padding = tf.zeros((padding_size, self._NUM_AUDIO_CHANNELS), dtype=tf.float32)
        audio = tf.concat([audio, padding], axis=0)
        audio_per_video = tf.math.floordiv(total_audio_frames + padding_size, total_video_frames)
        audio_per_video = tf.cast(audio_per_video, dtype=tf.int32)
        # audio_frames_per_sequence = tf.cast(audio_per_video * self._sequence_length, dtype=tf.int32)
        # max_video_idx = total_video_frames - self._sequence_length
        min_video_idx = tf.cast(tf.math.round(self._AUDIO_SAMPLES_OVERFLOW / audio_per_video) + 1, dtype=tf.int32)
        # max_video_idx = total_video_frames - self._sequence_length * self._VIDEO_FRAMES_PER_AUDIO * self._VIDEO_FRAME_HOP
        max_video_idx = tf.cast(tf.math.round(tf.cast(total_video_frames, tf.float32) - self._VIDEO_YAMNET_SEQUENCE * self._VIDEO_FRAME_HOP), tf.int32)

        start_video_idx = self._get_start_index(video_index, min_video_idx, max_video_idx)
        end_video_idx = tf.cast(start_video_idx, tf.float32) + self._VIDEO_YAMNET_SEQUENCE * self._VIDEO_FRAME_HOP
        sequence_indices = tf.linspace(tf.cast(start_video_idx, tf.float32), end_video_idx, tf.cast(self._VIDEO_YAMNET_SEQUENCE, tf.int32))
        # sequence_indices = tf.range(start_video_idx, end_video_idx, self._VIDEO_FRAME_HOP, dtype=tf.float32)
        sequence_indices = tf.cast(tf.math.round(sequence_indices), tf.int32)

        # 1. Generate image file paths using tf.map_fn
        image_paths = tf.map_fn(
            fn=lambda x: tf.strings.join([video_frames, "frame_" + tf.strings.as_string(x) + ".jpg"], separator="/"),
            elems=sequence_indices,
            fn_output_signature=tf.string,
            parallel_iterations=16
        )

        # 2. Decode JPEGs and resize using tf.map_fn
        video_sequence = tf.map_fn(
            fn=self._get_video_sequence,
            elems=image_paths,
            fn_output_signature=tf.float32,
            parallel_iterations=16
        )

        # image_paths = tf.vectorized_map(lambda x: tf.strings.join([video_frames, "frame_" + tf.strings.as_string(x) + ".jpg"], separator="/"), sequence_indices)
        # video_sequence = tf.vectorized_map(self._get_video_sequence, image_paths)
        # video_sequence = self._normalize_data(video_sequence)

        # Select window hop
        # frame_step = self._get_frame_step(audio_frames_per_sequence)
        
        start_audio_idx = start_video_idx * audio_per_video - self._AUDIO_SAMPLES_OVERFLOW
        end_audio_idx = start_audio_idx + self._YAMNET_SEQUENCE_SAMPLES
        indices = tf.range(start_audio_idx, end_audio_idx)
        audio_segment = tf.gather(audio, indices, axis=0)
        audio_segment = tf.transpose(audio_segment)
        audio_segment = tf.reduce_mean(audio_segment, axis=0)
        waveform_padded = pad_waveform(audio_segment, Params)
        _, spectral_features = waveform_to_log_mel_spectrogram_patches(waveform_padded, Params)
        # processed_audio_segment = self._get_processed_audio(audio_segment, frame_step)

        label_array = tf.gather(self._ragged_labels_data, video_index)
        labels = tf.gather(label_array, sequence_indices, axis=0)

        label, is_transition_sequence = self._get_final_label(labels)
        video_audio_lag = tf.divide((sequence_indices[-1] * audio_per_video + self._AUDIO_SAMPLES_OVERFLOW - end_audio_idx), tf.cast(self._AUDIO_SAMPLE_RATE, tf.int32))

        metadata = {
            'video_path': tf.strings.split(video_path, sep="/")[-1],
            'video_indices': sequence_indices,
            'video_channel': video_channel,
            'video_detail': video_detail,
            'is_transition': is_transition_sequence,
            'video_audio_lag': video_audio_lag
        }

        return (spectral_features, video_sequence), label, metadata

    # def _get_final_label(self, labels):

    #     transition_check = tf.equal(labels, 2)
    #     contains_transition = tf.reduce_any(transition_check)
    #     if contains_transition: # has black frame(s)
    #         oldest_transition = tf.cast(tf.argmax(tf.cast(transition_check, tf.int32)) + 1, dtype=tf.int32)
    #         age_in_sequence = tf.divide(self._sequence_length * self._VIDEO_FRAMES_PER_AUDIO - oldest_transition, self._sequence_length * self._VIDEO_FRAMES_PER_AUDIO)
    #         is_recent = tf.less_equal(tf.cast(age_in_sequence, dtype=tf.float32), self._MAX_AGE_IN_SEQ)
    #         if is_recent:
    #             label = 2
    #         else: # transition is NOT recent, choose most recent frame as the label
    #             label = labels[-1]
    #     else: # no black frame(s)
    #         unique_values, _, counts = tf.compat.v1.unique_with_counts(labels)
    #         if tf.equal(tf.shape(unique_values)[0], 1): # all labels in entire sequence are the same
    #             label = unique_values[0]
    #         else:
    #             recent_mask = tf.equal(labels, labels[-1])
    #             oldest_recent = tf.cast(tf.argmax(tf.cast(recent_mask, tf.int32)) + 1, dtype=tf.int32)
    #             age_in_sequence = tf.divide(self._sequence_length * self._VIDEO_FRAMES_PER_AUDIO - oldest_recent, self._sequence_length * self._VIDEO_FRAMES_PER_AUDIO)
    #             is_recent = tf.less_equal(tf.cast(age_in_sequence, dtype=tf.float32), self._MAX_AGE_IN_SEQ)
    #             if is_recent: # instant transition
    #                 label = 2
    #             else:
    #                 label = labels[-1]

    #     return label

    def _get_final_label(self, labels):

        # Ensure integer labels shape [sequence_length]
        labels = tf.cast(labels, tf.int32)
        # num_frames = tf.shape(labels)[0]
        
        # # 1. Generate linear weights favoring the rightmost frames
        # # Example for 5 frames: [1.0, 2.0, 3.0, 4.0, 5.0]
        # weights = tf.range(1, num_frames + 1, dtype=tf.float32)
        
        # # 2. One-hot encode the frame labels to shape [num_frames, num_classes]
        # one_hot_labels = tf.one_hot(labels, depth=self._num_classes, dtype=tf.float32)
        
        # # 3. Multiply each frame's one-hot vector by its recency weight
        # weighted_one_hot = one_hot_labels * tf.expand_dims(weights, axis=-1)
        
        # # 4. Sum weighted occurrences across the sequence length
        # weighted_counts = tf.reduce_sum(weighted_one_hot, axis=0)
        
        # # 5. Normalize by total weight sum to yield a soft probability vector summing to 1.0
        # soft_label = weighted_counts / tf.reduce_sum(weighted_counts)

        is_transition_sequence = 0
        # Check for black frames (class 2)
        has_black_frame = tf.reduce_any(tf.equal(labels, 2))

        # Check for instant transition (contains both 0 and 1)
        has_class_0 = tf.reduce_any(tf.equal(labels, 0))
        has_class_1 = tf.reduce_any(tf.equal(labels, 1))
        has_instant_transition = tf.logical_and(has_class_0, has_class_1)

        # If any transition indicator is present in the sequence
        if tf.logical_or(has_black_frame, has_instant_transition):
            is_transition_sequence = 1
        
        return (labels[-1], is_transition_sequence)


    def _get_start_index(self, video_index, min_video_idx, max_video_idx):

        # random_class = tf.random.uniform(shape=[], minval=0, maxval=self._num_classes, dtype=tf.int32)
        random_class_matrix = tf.random.categorical(self._CLASS_PROBABILITIES, num_samples=1, dtype=tf.int32)
        random_class = random_class_matrix[0, 0]
        if tf.equal(random_class, 2):

            transitions = tf.gather(self._ragged_transitions_data, video_index)
            instant_transitions = tf.gather(self._ragged_instant_transitions_data, video_index)
            num_transtion_frames = tf.shape(transitions)[0]
            num_instant_transitions = tf.shape(instant_transitions)[0]

            has_transitions = tf.greater(num_transtion_frames, 0)
            has_instant_transitions = tf.greater(num_instant_transitions, 0)
            if tf.logical_or(has_transitions, has_instant_transitions):
                if has_instant_transitions:
                    random_transition_idx = tf.random.uniform(shape=[], minval=0, maxval=num_instant_transitions, dtype=tf.int32)
                    transition_frame = tf.gather(instant_transitions, random_transition_idx)[0]
                else: # has_transitions
                    random_transition_idx = tf.random.uniform(shape=[], minval=0, maxval=num_transtion_frames, dtype=tf.int32)
                    transition_frame = tf.gather(transitions, random_transition_idx)

                shift_scale = tf.random.uniform(shape=[], minval=self._TRANSITION_SHIFT[0], maxval=self._TRANSITION_SHIFT[1], dtype=tf.float32)
                shift_from_transition = tf.cast(tf.math.floor(shift_scale * tf.cast(self._VIDEO_YAMNET_SEQUENCE, dtype=tf.float32)), dtype=tf.int32)
                greater_than_min = tf.greater_equal(transition_frame - shift_from_transition, min_video_idx)
                less_than_max = tf.less_equal(transition_frame - shift_from_transition, max_video_idx)
                if tf.logical_and(greater_than_min, less_than_max):
                    start_video_idx = transition_frame - shift_from_transition
                else:
                    start_video_idx = tf.random.uniform(shape=[], minval=min_video_idx, maxval=max_video_idx+1, dtype=tf.int32)
            else:
                start_video_idx = tf.random.uniform(shape=[], minval=min_video_idx, maxval=max_video_idx+1, dtype=tf.int32)
        else:
            start_video_idx = tf.random.uniform(shape=[], minval=min_video_idx, maxval=max_video_idx+1, dtype=tf.int32)
        
        return start_video_idx
    
    def _get_video_sequence(self, video_path):

        frame = tf.io.decode_jpeg(tf.io.read_file(video_path), channels=3)
        # frame = tf.reverse(frame, axis=[-1]) # RGB to BGR
        # frame = tf.image.convert_image_dtype(frame, tf.float32)
        frame = tf.image.resize(frame, self._target_shape)
        # frame = (frame - self._IMAGENET_MEAN) / self._IMAGENET_STD

        return frame

    def _create_mfcc_filterbank(self):

        mfcc_filterbank = tf.signal.linear_to_mel_weight_matrix(
            num_mel_bins=self._NUM_FILTERS, 
            num_spectrogram_bins=(self._N_TAPS // 2 + 1), 
            sample_rate=self._AUDIO_SAMPLE_RATE, 
            lower_edge_hertz=self._FMIN, 
            upper_edge_hertz=self._FMAX
        )

        return mfcc_filterbank

    def _create_gtcc_filterbank(self):

        erb_min = 21.4 * np.log10(4.37e-3 * self._FMIN + 1)
        erb_max = 21.4 * np.log10(4.37e-3 * self._FMAX + 1)
        erb_pts = np.linspace(erb_min, erb_max, self._NUM_FILTERS)
        f_centers = (10**(erb_pts / 21.4) - 1) / 4.37e-3

        gtcc_filterbank = np.zeros((len(f_centers), self._N_TAPS // 2 + 1))
        for i, fc in enumerate(f_centers):
            fc = fc.astype(int) - .0001
            fir_magnitude = self._design_gammatone_fir(fc)
            gtcc_filterbank[i,:] = fir_magnitude
        
        return tf.transpose(tf.convert_to_tensor(gtcc_filterbank, dtype=tf.float32))

    def _design_gammatone_fir(self, fc, order=4):

        t = np.arange(self._N_TAPS) / self._AUDIO_SAMPLE_RATE
        erb = 24.7 * (4.37 * fc / 1000 + 1)
        b = 1.019 * erb

        gt_ir = (t**(order-1)) * np.exp(-2 * np.pi * b * t) * np.cos(2 * np.pi * fc * t)
        gt_ir = gt_ir / np.sum(np.abs(gt_ir))
        fir_coeffs = np.fft.rfft(gt_ir)

        magnitude = np.abs(fir_coeffs)

        return magnitude
    
    def _get_frame_step(self, audio_frames_per_sequence):

        audio_len = tf.cast(audio_frames_per_sequence, dtype=tf.float32)
        num_cepstral_frames = tf.cast(self._NUM_CEPSTRAL_FRAMES, dtype=tf.float32)
        win_hop_lower = (audio_len - self._AUDIO_SAMPLE_RATE * self._WINDOW_LENGTH) / (self._AUDIO_SAMPLE_RATE * num_cepstral_frames)
        win_hop_upper = (audio_len - self._AUDIO_SAMPLE_RATE * self._WINDOW_LENGTH) / (self._AUDIO_SAMPLE_RATE * (num_cepstral_frames - 1.0))
        win_hop_lower = tf.math.ceil(win_hop_lower * 10**5) / 10**5
        win_hop_upper = tf.math.floor(win_hop_upper * 10**5) / 10**5
        win_hop = tf.random.uniform(
            shape=[],
            minval=win_hop_lower, 
            maxval=win_hop_upper,
            dtype=tf.float32)

        frame_step = tf.cast(win_hop * self._AUDIO_SAMPLE_RATE, tf.int32)
        return frame_step

    def _normalize_data(self, data):

        mean = tf.math.reduce_mean(data)
        variance = tf.math.reduce_variance(data)

        epsilon = 1e-7  # Prevents division by zero
        std_dev = tf.math.sqrt(variance + epsilon)
        normalized_data = (data - mean) / std_dev

        return normalized_data

    def _get_processed_audio(self, audio_segment, frame_step):

        audio_segment = tf.transpose(audio_segment)
        audio_segment = tf.cast(audio_segment[...], dtype=tf.float32)
        audio_segment = tf.reduce_mean(audio_segment, axis=0)
        audio_segment, _ = tf.linalg.normalize(audio_segment)
        emphasis = audio_segment[..., 1:] - 0.97 * audio_segment[..., :-1]
        audio_segment = tf.concat([audio_segment[...,:1], emphasis], axis=0)

        stft = tf.signal.stft(
            audio_segment,
            frame_length=self._N_TAPS,
            frame_step=frame_step,
            window_fn=tf.signal.hamming_window
        )

        spectrogram = tf.abs(stft)

        mel_spectrogram = tf.tensordot(spectrogram, self._MFCC_FILTERBANK, 1)
        log_mel_spectrogram = tf.math.log(mel_spectrogram + 1e-6)
        mfcc_coefficients = tf.signal.mfccs_from_log_mel_spectrograms(log_mel_spectrogram)
        mfcc_coefficients = mfcc_coefficients[..., :self._NUM_CEPSTRAL_FRAMES, :self._NUM_CEPSTRAL_COEFFS]
        mfcc_coefficients = self._normalize_data(mfcc_coefficients)

        gammatone_spectrogram = tf.tensordot(spectrogram, self._GTCC_FILTERBANK, 1)
        log_gammatone_spectrogram = tf.math.log(gammatone_spectrogram + 1e-10)
        gtcc_coefficients = tf.signal.dct(log_gammatone_spectrogram, type=2, norm='ortho')
        gtcc_coefficients = gtcc_coefficients[..., :self._NUM_CEPSTRAL_FRAMES, :self._NUM_CEPSTRAL_COEFFS]
        gtcc_coefficients = self._normalize_data(gtcc_coefficients)

        processed_audio_segment = tf.stack([mfcc_coefficients, gtcc_coefficients], axis=-1)

        return processed_audio_segment