"""
Feature Extraction Module
=========================
Comprehensive audio feature extraction for voice forensics.
All features work without training data and are based on acoustic properties.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import librosa
from scipy import signal, stats
from scipy.fft import fft
import structlog

from app.config import settings
from app.preprocessing import ProcessedAudio

logger = structlog.get_logger(__name__)


@dataclass
class ExtractedFeatures:
    """Container for all extracted audio features."""
    # Spectral features
    mel_spectrogram: np.ndarray = field(default_factory=lambda: np.array([]))
    spectral_flatness: float = 0.0
    spectral_centroid_mean: float = 0.0
    spectral_centroid_std: float = 0.0
    spectral_bandwidth_mean: float = 0.0
    spectral_rolloff_mean: float = 0.0
    
    # CQCC features
    cqcc: np.ndarray = field(default_factory=lambda: np.array([]))
    cqcc_mean: np.ndarray = field(default_factory=lambda: np.array([]))
    cqcc_std: np.ndarray = field(default_factory=lambda: np.array([]))
    
    # Pitch and voice quality
    pitch_mean: float = 0.0
    pitch_std: float = 0.0
    pitch_jitter: float = 0.0  # Cycle-to-cycle pitch variation
    shimmer: float = 0.0  # Amplitude variation
    harmonics_to_noise_ratio: float = 0.0
    
    # Temporal features
    zero_crossing_rate: float = 0.0
    pause_durations: List[float] = field(default_factory=list)
    pause_entropy: float = 0.0
    speech_rate: float = 0.0
    
    # Phase coherence
    phase_coherence: float = 0.0
    phase_variance: float = 0.0
    
    # Statistical features
    kurtosis: float = 0.0
    skewness: float = 0.0
    
    # Quality indicators
    extraction_success: bool = True
    partial_extraction: bool = False
    failed_features: List[str] = field(default_factory=list)


class FeatureExtractor:
    """
    Extracts forensic audio features for AI voice detection.
    
    Features are designed to detect artifacts common in AI-generated speech:
    - Unnaturally consistent pitch patterns
    - Regular pause intervals
    - Phase discontinuities
    - Spectral uniformity
    """
    
    def __init__(self):
        self.config = settings.features
        
    def extract(self, audio: ProcessedAudio) -> ExtractedFeatures:
        """
        Extract features from processed audio - optimized for low memory.
        
        Uses graceful degradation - if one feature fails,
        others are still extracted.
        """
        logger.info("Starting feature extraction (memory-optimized)")
        
        features = ExtractedFeatures()
        waveform = audio.waveform
        sr = audio.sample_rate
        
        # Extract only essential features for memory efficiency
        # Skip CQCC and phase features (expensive)
        self._extract_spectral_features(waveform, sr, features)
        # Skip CQCC - too memory intensive for Render free tier
        # self._extract_cqcc_features(waveform, sr, features)
        self._extract_pitch_features(waveform, sr, features)
        self._extract_temporal_features(waveform, sr, features)
        # Skip phase features - expensive FFT operations
        # self._extract_phase_features(waveform, sr, features)
        self._extract_statistical_features(waveform, features)
        
        # Set overall success flag
        features.extraction_success = len(features.failed_features) == 0
        features.partial_extraction = len(features.failed_features) > 0 and len(features.failed_features) < 6
        
        logger.info(
            "Feature extraction complete",
            success=features.extraction_success,
            failed=features.failed_features
        )
        
        return features
    
    def _extract_spectral_features(
        self, 
        waveform: np.ndarray, 
        sr: int, 
        features: ExtractedFeatures
    ) -> None:
        """Extract spectral domain features (memory-optimized)."""
        try:
            # Skip storing full mel spectrogram to save memory
            # Just compute statistics we need
            mel_spec = librosa.feature.melspectrogram(
                y=waveform,
                sr=sr,
                n_mels=self.config.n_mels,
                n_fft=self.config.n_fft,
                hop_length=self.config.hop_length
            )
            # Store only a small summary, not the full spectrogram
            features.mel_spectrogram = np.array([np.mean(mel_spec), np.std(mel_spec)], dtype=np.float32)
            del mel_spec  # Free memory immediately
            
            # Spectral flatness (Wiener entropy)
            # AI voices tend to have lower spectral flatness (more tonal)
            flatness = librosa.feature.spectral_flatness(
                y=waveform,
                n_fft=self.config.n_fft,
                hop_length=self.config.hop_length
            )
            features.spectral_flatness = float(np.mean(flatness))
            del flatness
            
            # Spectral centroid
            centroid = librosa.feature.spectral_centroid(
                y=waveform,
                sr=sr,
                n_fft=self.config.n_fft,
                hop_length=self.config.hop_length
            )
            features.spectral_centroid_mean = float(np.mean(centroid))
            features.spectral_centroid_std = float(np.std(centroid))
            del centroid
            
            # Spectral bandwidth
            bandwidth = librosa.feature.spectral_bandwidth(
                y=waveform,
                sr=sr,
                n_fft=self.config.n_fft,
                hop_length=self.config.hop_length
            )
            features.spectral_bandwidth_mean = float(np.mean(bandwidth))
            del bandwidth
            
            # Spectral rolloff
            rolloff = librosa.feature.spectral_rolloff(
                y=waveform,
                sr=sr,
                n_fft=self.config.n_fft,
                hop_length=self.config.hop_length
            )
            features.spectral_rolloff_mean = float(np.mean(rolloff))
            del rolloff
            
            logger.debug("Spectral features extracted successfully")
            
        except Exception as e:
            logger.error("Spectral feature extraction failed", error=str(e))
            features.failed_features.append("spectral")
    
    def _extract_cqcc_features(
        self,
        waveform: np.ndarray,
        sr: int,
        features: ExtractedFeatures
    ) -> None:
        """
        Extract Constant-Q Cepstral Coefficients (CQCC) - memory optimized.
        CQCCs are effective for detecting synthetic speech.
        """
        try:
            # Calculate appropriate number of bins for the sample rate
            # fmax should not exceed Nyquist frequency
            fmax = sr / 2 * 0.9  # 90% of Nyquist
            fmin = librosa.note_to_hz('C2')  # ~65 Hz
            
            # Calculate bins dynamically - reduced for memory
            n_octaves = int(np.log2(fmax / fmin))
            n_bins = min(n_octaves * 12, self.config.n_cqcc * 4)
            
            # Compute CQT (Constant-Q Transform)
            cqt = np.abs(librosa.cqt(
                waveform,
                sr=sr,
                hop_length=self.config.hop_length,
                fmin=fmin,
                n_bins=n_bins,
                bins_per_octave=12
            ))
            
            # Convert to log scale
            cqt_db = librosa.amplitude_to_db(cqt, ref=np.max)
            del cqt  # Free memory
            
            # Apply DCT to get cepstral coefficients
            from scipy.fftpack import dct
            cqcc = dct(cqt_db, axis=0, type=2, norm='ortho')[:self.config.n_cqcc]
            del cqt_db  # Free memory
            
            # Store only statistics, not full array
            features.cqcc = np.array([])  # Don't store full array
            features.cqcc_mean = np.mean(cqcc, axis=1).astype(np.float32)
            features.cqcc_std = np.std(cqcc, axis=1).astype(np.float32)
            del cqcc
            
            logger.debug("CQCC features extracted successfully")
            
        except Exception as e:
            logger.error("CQCC feature extraction failed", error=str(e))
            features.failed_features.append("cqcc")
    
    def _extract_pitch_features(
        self,
        waveform: np.ndarray,
        sr: int,
        features: ExtractedFeatures
    ) -> None:
        """
        Extract pitch-related features including jitter and shimmer.
        Human voices have natural micro-variations; AI voices are often too perfect.
        OPTIMIZED: Uses faster yin instead of pyin, simplified HNR.
        """
        try:
            # Use faster yin instead of pyin (much faster, ~10x speedup)
            # Limit to first 2 seconds for speed
            max_samples = min(len(waveform), sr * 2)
            waveform_short = waveform[:max_samples]
            
            f0 = librosa.yin(
                waveform_short,
                fmin=80,  # Lower bound for human voice
                fmax=600,  # Upper bound for most voices
                sr=sr,
                hop_length=self.config.hop_length * 2  # Larger hop for speed
            )
            
            # Filter to valid values
            valid_f0 = f0[(f0 > 50) & (f0 < 600)]
            
            if len(valid_f0) > 5:
                features.pitch_mean = float(np.mean(valid_f0))
                features.pitch_std = float(np.std(valid_f0))
                
                # Jitter: cycle-to-cycle pitch variation
                pitch_diff = np.abs(np.diff(valid_f0))
                features.pitch_jitter = float(np.mean(pitch_diff) / (np.mean(valid_f0) + 1e-8))
                
                # Simplified shimmer using RMS energy instead of Hilbert transform
                frame_length = int(sr * 0.025)  # 25ms frames
                hop = frame_length // 2
                n_frames = (len(waveform_short) - frame_length) // hop
                
                if n_frames > 1:
                    frame_energies = np.array([
                        np.sqrt(np.mean(waveform_short[i*hop:i*hop+frame_length]**2))
                        for i in range(min(n_frames, 50))  # Limit frames for speed
                    ])
                    amp_diff = np.abs(np.diff(frame_energies))
                    features.shimmer = float(np.mean(amp_diff) / (np.mean(frame_energies) + 1e-8))
                
                # Simplified HNR estimation (fast approximation)
                features.harmonics_to_noise_ratio = self._compute_hnr_fast(waveform_short, sr)
                
            else:
                logger.warning("Insufficient voiced segments for pitch analysis")
                features.failed_features.append("pitch")
                
            logger.debug("Pitch features extracted successfully")
            
        except Exception as e:
            logger.error("Pitch feature extraction failed", error=str(e))
            features.failed_features.append("pitch")
    
    def _compute_hnr_fast(self, waveform: np.ndarray, sr: int) -> float:
        """Compute Harmonics-to-Noise Ratio (fast approximation)."""
        try:
            # Fast HNR approximation using spectral method
            # Sample only 10 frames for speed
            frame_length = int(sr * 0.04)  # 40ms
            n_frames = min(10, len(waveform) // frame_length)
            
            if n_frames < 2:
                return 10.0  # Default value
            
            hnr_values = []
            step = len(waveform) // n_frames
            
            for i in range(n_frames):
                start = i * step
                if start + frame_length > len(waveform):
                    break
                frame = waveform[start:start + frame_length]
                
                # Use FFT-based approach (faster than autocorrelation)
                spectrum = np.abs(np.fft.rfft(frame))
                
                # Estimate harmonic energy (peaks) vs noise (valleys)
                if len(spectrum) > 10:
                    sorted_spec = np.sort(spectrum)
                    # Harmonic energy: top 20% of spectrum
                    harmonic = np.mean(sorted_spec[-len(sorted_spec)//5:])
                    # Noise energy: bottom 50%
                    noise = np.mean(sorted_spec[:len(sorted_spec)//2]) + 1e-10
                    
                    hnr = 10 * np.log10(harmonic / noise)
                    if not np.isnan(hnr) and not np.isinf(hnr) and -20 < hnr < 40:
                        hnr_values.append(hnr)
            
            return float(np.mean(hnr_values)) if hnr_values else 10.0
            
        except Exception:
            return 10.0
    
    def _extract_temporal_features(
        self,
        waveform: np.ndarray,
        sr: int,
        features: ExtractedFeatures
    ) -> None:
        """
        Extract temporal features including pause patterns.
        AI speech often has unnaturally regular pause patterns.
        """
        try:
            # Zero crossing rate
            zcr = librosa.feature.zero_crossing_rate(
                waveform,
                frame_length=self.config.n_fft,
                hop_length=self.config.hop_length
            )
            features.zero_crossing_rate = float(np.mean(zcr))
            
            # Detect pauses (silence regions)
            # Compute RMS energy
            rms = librosa.feature.rms(
                y=waveform,
                frame_length=self.config.n_fft,
                hop_length=self.config.hop_length
            )[0]
            
            # Threshold for silence detection
            silence_threshold = np.mean(rms) * 0.1
            is_silent = rms < silence_threshold
            
            # Find pause durations
            pause_durations = []
            in_pause = False
            pause_start = 0
            
            frame_duration = self.config.hop_length / sr
            
            for i, silent in enumerate(is_silent):
                if silent and not in_pause:
                    in_pause = True
                    pause_start = i
                elif not silent and in_pause:
                    in_pause = False
                    pause_length = (i - pause_start) * frame_duration
                    if pause_length > 0.05:  # Minimum 50ms pause
                        pause_durations.append(pause_length)
            
            features.pause_durations = pause_durations
            
            # Pause entropy - measures regularity of pauses
            # Lower entropy = more regular pauses (AI characteristic)
            if len(pause_durations) > 2:
                # Normalize pause durations
                pause_arr = np.array(pause_durations)
                pause_normalized = pause_arr / (np.sum(pause_arr) + 1e-8)
                
                # Compute entropy
                features.pause_entropy = float(stats.entropy(pause_normalized + 1e-10))
            else:
                features.pause_entropy = 2.0  # Default (moderate entropy)
            
            # Estimate speech rate (syllables per second approximation)
            # Using energy peaks as syllable proxy
            rms_smooth = np.convolve(rms, np.ones(5)/5, mode='same')
            peaks, _ = signal.find_peaks(rms_smooth, distance=int(0.1 * sr / self.config.hop_length))
            
            if len(peaks) > 0:
                audio_duration = len(waveform) / sr
                features.speech_rate = len(peaks) / audio_duration
            
            logger.debug("Temporal features extracted successfully")
            
        except Exception as e:
            logger.error("Temporal feature extraction failed", error=str(e))
            features.failed_features.append("temporal")
    
    def _extract_phase_features(
        self,
        waveform: np.ndarray,
        sr: int,
        features: ExtractedFeatures
    ) -> None:
        """
        Extract phase coherence features.
        AI-generated audio may have phase artifacts from synthesis.
        """
        try:
            # Compute STFT
            stft = librosa.stft(
                waveform,
                n_fft=self.config.n_fft,
                hop_length=self.config.hop_length
            )
            
            # Extract phase
            phase = np.angle(stft)
            
            # Phase derivative (instantaneous frequency)
            phase_diff = np.diff(phase, axis=1)
            
            # Unwrap phase differences
            phase_diff_unwrapped = np.unwrap(phase_diff, axis=1)
            
            # Phase coherence: measure of phase consistency across frames
            # AI voices may have unnatural phase patterns
            phase_variance = np.var(phase_diff_unwrapped, axis=1)
            features.phase_variance = float(np.mean(phase_variance))
            
            # Phase coherence metric
            # Compute circular variance
            circular_mean = np.abs(np.mean(np.exp(1j * phase_diff), axis=1))
            features.phase_coherence = float(np.mean(circular_mean))
            
            logger.debug("Phase features extracted successfully")
            
        except Exception as e:
            logger.error("Phase feature extraction failed", error=str(e))
            features.failed_features.append("phase")
    
    def _extract_statistical_features(
        self,
        waveform: np.ndarray,
        features: ExtractedFeatures
    ) -> None:
        """Extract statistical distribution features."""
        try:
            features.kurtosis = float(stats.kurtosis(waveform))
            features.skewness = float(stats.skew(waveform))
            
            logger.debug("Statistical features extracted successfully")
            
        except Exception as e:
            logger.error("Statistical feature extraction failed", error=str(e))
            features.failed_features.append("statistical")


# Singleton instance
feature_extractor = FeatureExtractor()
