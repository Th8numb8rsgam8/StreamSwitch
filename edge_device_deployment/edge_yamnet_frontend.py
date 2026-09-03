import numpy as np

class TFLiteYAMNetFrontend:
    def __init__(self):
        self.sample_rate = 16000
        self.stft_window_seconds = 0.025   # 25ms
        self.stft_hop_seconds = 0.010      # 10ms
        self.patch_window_seconds = 0.96   # 960ms
        self.patch_hop_seconds = 0.48      # 480ms
        self.mel_bands = 64
        self.mel_min_hz = 125.0
        self.mel_max_hz = 7500.0
        self.log_offset = 0.001

        self.win_length = int(round(self.sample_rate * self.stft_window_seconds))  # 400
        self.hop_length = int(round(self.sample_rate * self.stft_hop_seconds))     # 160
        self.n_fft = 512

        # 1. Exact TF Periodic Hann Window
        self.window = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(self.win_length) / self.win_length)).astype(np.float32)

        # 2. Build TF-aligned Mel Matrix
        self.mel_matrix = self._build_tf_mel_matrix()

    def _build_tf_mel_matrix(self):
        num_spectrogram_bins = self.n_fft // 2 + 1  # 257
        linear_freqs = np.linspace(0.0, self.sample_rate / 2.0, num_spectrogram_bins)

        def hz_to_mel(frequencies):
            return 2595.0 * np.log10(1.0 + (frequencies / 700.0))

        def mel_to_hz(mels):
            return 700.0 * (10.0 ** (mels / 2595.0) - 1.0)

        min_mel = hz_to_mel(self.mel_min_hz)
        max_mel = hz_to_mel(self.mel_max_hz)
        mel_endpoints = np.linspace(min_mel, max_mel, self.mel_bands + 2)
        hz_endpoints = mel_to_hz(mel_endpoints)

        mel_matrix = np.zeros((num_spectrogram_bins, self.mel_bands), dtype=np.float32)
        for i in range(self.mel_bands):
            lower = hz_endpoints[i]
            center = hz_endpoints[i + 1]
            upper = hz_endpoints[i + 2]

            up = (linear_freqs - lower) / (center - lower)
            down = (upper - linear_freqs) / (upper - center)

            mel_matrix[:, i] = np.maximum(0.0, np.minimum(up, down))

        return mel_matrix

    def get_log_mel_spectrogram(self, mono_pcm_84480):
        """
        Input: (84480,) float32 array in [-1.0, 1.0]
        Output: (1, 10, 96, 64) float32 array
        """
        # 1. Extract 10 patches (15,360 samples each, hop 7,680)
        # Using explicit 2D striding guarantees (10, 15360)
        patch_samples = 15360
        patch_hop = 7680
        
        patch_strides = (mono_pcm_84480.strides[0] * patch_hop, mono_pcm_84480.strides[0])
        patches = np.lib.stride_tricks.as_strided(
            mono_pcm_84480, shape=(10, patch_samples), strides=patch_strides
        )  # (10, 15360)

        # 2. For each 0.96s patch, extract 96 STFT frames (400 samples each, hop 160)
        stft_strides = (patches.strides[0], patches.strides[1] * self.hop_length, patches.strides[1])
        stft_frames = np.lib.stride_tricks.as_strided(
            patches, shape=(10, 96, self.win_length), strides=stft_strides
        )  # (10, 96, 400)

        # 3. Apply Windowing + Real FFT -> (10, 96, 257)
        stft = np.fft.rfft(stft_frames * self.window, n=self.n_fft)

        # 4. Magnitude Spectrogram -> (10, 96, 257)
        magnitude_spectrogram = np.abs(stft).astype(np.float32)

        # 5. Multiply by Mel Matrix -> (10, 96, 257) @ (257, 64) = (10, 96, 64)
        mel_spectrogram = np.matmul(magnitude_spectrogram, self.mel_matrix)

        # 6. Log Compression
        log_mel_spectrogram = np.log(mel_spectrogram + self.log_offset).astype(np.float32)

        # 7. Add Batch Dimension -> (1, 10, 96, 64)
        return np.expand_dims(log_mel_spectrogram, axis=0)