"""
Signal processing utilities for nanopore data preprocessing.
Handles normalization, filtering, and feature extraction.
"""

import numpy as np
from scipy import signal
from scipy.ndimage import median_filter


class SignalProcessor:
    """
    Preprocesses raw nanopore electrical signals for neural network input.
    """
    
    def __init__(self, normalization='zscore', apply_median_filter=True, 
                 median_kernel_size=5, apply_bandpass=False):
        """
        Args:
            normalization: Type of normalization ('zscore', 'minmax', or 'mad')
            apply_median_filter: Whether to apply median filtering
            median_kernel_size: Kernel size for median filter
            apply_bandpass: Whether to apply bandpass filter
        """
        self.normalization = normalization
        self.apply_median_filter = apply_median_filter
        self.median_kernel_size = median_kernel_size
        self.apply_bandpass = apply_bandpass
        
    def normalize(self, raw_signal):
        """
        Normalize the signal to standardize input range.
        
        Args:
            raw_signal: Raw electrical current measurements
            
        Returns:
            Normalized signal
        """
        signal_array = np.array(raw_signal, dtype=np.float32)
        
        if self.normalization == 'zscore':
            # Z-score normalization (mean=0, std=1)
            mean = np.mean(signal_array)
            std = np.std(signal_array)
            if std < 1e-6:
                std = 1.0
            normalized = (signal_array - mean) / std
            
        elif self.normalization == 'minmax':
            # Min-max normalization to [0, 1]
            min_val = np.min(signal_array)
            max_val = np.max(signal_array)
            if max_val - min_val < 1e-6:
                normalized = signal_array - min_val
            else:
                normalized = (signal_array - min_val) / (max_val - min_val)
                
        elif self.normalization == 'mad':
            # Median Absolute Deviation (robust to outliers)
            median = np.median(signal_array)
            mad = np.median(np.abs(signal_array - median))
            if mad < 1e-6:
                mad = 1.0
            normalized = (signal_array - median) / (1.4826 * mad)
            
        else:
            normalized = signal_array
        
        return normalized
    
    def remove_drift(self, signal_array, window_size=200):
        """
        Remove baseline drift using moving average.
        
        Args:
            signal_array: Input signal
            window_size: Window for moving average
            
        Returns:
            Drift-corrected signal
        """
        # Calculate moving average (baseline)
        kernel = np.ones(window_size) / window_size
        baseline = np.convolve(signal_array, kernel, mode='same')
        
        # Subtract baseline
        corrected = signal_array - baseline
        
        return corrected
    
    def median_filtering(self, signal_array):
        """
        Apply median filter to remove spike noise.
        
        Args:
            signal_array: Input signal
            
        Returns:
            Filtered signal
        """
        filtered = median_filter(signal_array, size=self.median_kernel_size)
        return filtered
    
    def bandpass_filter(self, signal_array, lowcut=0.1, highcut=50.0, fs=4000.0, order=4):
        """
        Apply bandpass filter to remove low/high frequency noise.
        
        Args:
            signal_array: Input signal
            lowcut: Low cutoff frequency (Hz)
            highcut: High cutoff frequency (Hz)
            fs: Sampling frequency (Hz)
            order: Filter order
            
        Returns:
            Filtered signal
        """
        nyquist = 0.5 * fs
        low = lowcut / nyquist
        high = highcut / nyquist
        
        # Design Butterworth bandpass filter
        b, a = signal.butter(order, [low, high], btype='band')
        
        # Apply filter
        filtered = signal.filtfilt(b, a, signal_array)
        
        return filtered
    
    def segment_signal(self, signal_array, segment_length, overlap=0.5):
        """
        Segment long signal into overlapping windows.
        
        Args:
            signal_array: Input signal
            segment_length: Length of each segment
            overlap: Overlap fraction (0-1)
            
        Returns:
            List of signal segments
        """
        step = int(segment_length * (1 - overlap))
        segments = []
        
        for start in range(0, len(signal_array) - segment_length + 1, step):
            segment = signal_array[start:start + segment_length]
            segments.append(segment)
        
        return segments
    
    def extract_features(self, signal_array, window_size=10):
        """
        Extract statistical features from signal.
        
        Args:
            signal_array: Input signal
            window_size: Window for feature extraction
            
        Returns:
            Feature array
        """
        features = []
        
        # Mean
        mean_feat = np.convolve(signal_array, np.ones(window_size)/window_size, mode='same')
        features.append(mean_feat)
        
        # Standard deviation
        std_feat = np.array([np.std(signal_array[max(0, i-window_size//2):min(len(signal_array), i+window_size//2)])
                            for i in range(len(signal_array))])
        features.append(std_feat)
        
        # Difference (derivative approximation)
        diff_feat = np.diff(signal_array, prepend=signal_array[0])
        features.append(diff_feat)
        
        # Stack features
        feature_matrix = np.stack(features, axis=1)
        
        return feature_matrix
    
    def preprocess(self, raw_signal, remove_baseline_drift=True):
        """
        Complete preprocessing pipeline.
        
        Args:
            raw_signal: Raw nanopore signal
            remove_baseline_drift: Whether to remove drift
            
        Returns:
            Preprocessed signal
        """
        signal_array = np.array(raw_signal, dtype=np.float32)
        
        # Remove baseline drift
        if remove_baseline_drift:
            signal_array = self.remove_drift(signal_array)
        
        # Apply median filter
        if self.apply_median_filter:
            signal_array = self.median_filtering(signal_array)
        
        # Apply bandpass filter
        if self.apply_bandpass:
            signal_array = self.bandpass_filter(signal_array)
        
        # Normalize
        signal_array = self.normalize(signal_array)
        
        return signal_array
    
    def batch_preprocess(self, signal_list):
        """
        Preprocess a batch of signals.
        
        Args:
            signal_list: List of raw signals
            
        Returns:
            List of preprocessed signals
        """
        processed = [self.preprocess(sig) for sig in signal_list]
        return processed
