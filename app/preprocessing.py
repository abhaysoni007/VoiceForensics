"""
Audio Preprocessing Module
==========================
Robust audio preprocessing pipeline with graceful error handling.
Handles decoding, format conversion, normalization, and validation.
"""

import io
import base64
import tempfile
import os
from typing import Tuple, Optional
from dataclasses import dataclass
import numpy as np
import librosa
import soundfile as sf
from scipy import signal
import structlog

from app.config import settings

logger = structlog.get_logger(__name__)


class AudioProcessingError(Exception):
    """Custom exception for audio processing failures."""
    def __init__(self, message: str, error_code: str = "AUDIO_ERROR"):
        self.message = message
        self.error_code = error_code
        super().__init__(self.message)


@dataclass
class ProcessedAudio:
    """Container for processed audio data and metadata."""
    waveform: np.ndarray
    sample_rate: int
    duration_seconds: float
    original_sample_rate: int
    was_normalized: bool
    silence_trimmed: bool
    channels_mixed: bool
    
    @property
    def num_samples(self) -> int:
        return len(self.waveform)


class AudioPreprocessor:
    """
    Robust audio preprocessing pipeline.
    
    Handles:
    - Base64 decoding with validation
    - MP3 to WAV conversion
    - Sample rate normalization
    - Silence trimming
    - Duration validation
    - Corruption detection
    """
    
    def __init__(self):
        self.config = settings.audio
        self.target_sr = self.config.target_sample_rate
        
    def process(self, audio_base64: str) -> ProcessedAudio:
        """
        Main processing pipeline.
        
        Args:
            audio_base64: Base64-encoded MP3 audio
            
        Returns:
            ProcessedAudio object with normalized waveform
            
        Raises:
            AudioProcessingError: On any processing failure
        """
        logger.info("Starting audio preprocessing")
        
        # Step 1: Decode base64
        audio_bytes = self._decode_base64(audio_base64)
        
        # Step 2: Load and convert audio
        waveform, original_sr = self._load_audio(audio_bytes)
        
        # Free the audio bytes immediately to save memory
        del audio_bytes
        
        # Step 2.5: Limit to first 10 seconds for memory efficiency (Render 512MB limit)
        max_samples = original_sr * 10
        if len(waveform.flatten()) > max_samples:
            if waveform.ndim == 1:
                waveform = waveform[:max_samples]
            else:
                waveform = waveform[:, :max_samples]
            logger.info("Trimmed audio to 10 seconds for memory efficiency")
        
        # Convert to float32 to reduce memory usage by 50%
        waveform = waveform.astype(np.float32)
        
        # Step 3: Convert to mono if needed
        waveform, was_mixed = self._ensure_mono(waveform)
        
        # Step 4: Resample to target sample rate
        if original_sr != self.target_sr:
            waveform = self._resample(waveform, original_sr, self.target_sr)
        
        # Step 5: Normalize amplitude
        waveform, was_normalized = self._normalize(waveform)
        
        # Step 6: Trim silence
        waveform, was_trimmed = self._trim_silence(waveform)
        
        # Step 7: Validate duration
        duration = len(waveform) / self.target_sr
        self._validate_duration(duration)
        
        # Step 8: Final corruption check
        self._validate_audio_quality(waveform)
        
        result = ProcessedAudio(
            waveform=waveform,
            sample_rate=self.target_sr,
            duration_seconds=duration,
            original_sample_rate=original_sr,
            was_normalized=was_normalized,
            silence_trimmed=was_trimmed,
            channels_mixed=was_mixed
        )
        
        logger.info(
            "Audio preprocessing complete",
            duration=duration,
            samples=len(waveform),
            normalized=was_normalized,
            trimmed=was_trimmed
        )
        
        return result
    
    def _decode_base64(self, audio_base64: str) -> bytes:
        """Safely decode base64 audio data."""
        try:
            # Handle data URL format
            if ',' in audio_base64:
                audio_base64 = audio_base64.split(',', 1)[1]
            
            # Remove whitespace
            audio_base64 = audio_base64.strip()
            
            # Decode
            audio_bytes = base64.b64decode(audio_base64, validate=True)
            
            # Validate minimum size
            if len(audio_bytes) < 100:
                raise AudioProcessingError(
                    "Audio data too small",
                    "AUDIO_TOO_SMALL"
                )
            
            # Check size limit
            max_size = settings.api.max_request_size_mb * 1024 * 1024
            if len(audio_bytes) > max_size:
                raise AudioProcessingError(
                    f"Audio exceeds maximum size of {settings.api.max_request_size_mb}MB",
                    "AUDIO_TOO_LARGE"
                )
            
            logger.debug("Base64 decoded successfully", size_bytes=len(audio_bytes))
            return audio_bytes
            
        except base64.binascii.Error as e:
            raise AudioProcessingError(
                f"Invalid base64 encoding: {str(e)}",
                "INVALID_BASE64"
            )
    
    def _load_audio(self, audio_bytes: bytes) -> Tuple[np.ndarray, int]:
        """Load audio from bytes, handling MP3 format."""
        try:
            # Create temp file for librosa to read (MP3 format per problem statement)
            with tempfile.NamedTemporaryFile(suffix='.mp3', delete=False) as tmp:
                tmp.write(audio_bytes)
                tmp_path = tmp.name
            
            try:
                # Load with librosa (handles MP3 conversion internally)
                waveform, sr = librosa.load(
                    tmp_path,
                    sr=None,  # Keep original sample rate initially
                    mono=False  # Keep channels for analysis
                )
                
                logger.debug("Audio loaded", sample_rate=sr, shape=waveform.shape)
                return waveform, sr
                
            finally:
                # Clean up temp file
                try:
                    os.unlink(tmp_path)
                except:
                    pass
                    
        except Exception as e:
            logger.error("Failed to load audio", error=str(e))
            raise AudioProcessingError(
                f"Failed to decode audio: {str(e)}",
                "AUDIO_DECODE_ERROR"
            )
    
    def _ensure_mono(self, waveform: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Convert stereo to mono if needed."""
        if waveform.ndim == 1:
            return waveform, False
        
        if waveform.ndim == 2:
            # Average channels
            mono = np.mean(waveform, axis=0)
            logger.debug("Converted stereo to mono")
            return mono, True
        
        raise AudioProcessingError(
            f"Unexpected audio dimensions: {waveform.ndim}",
            "INVALID_AUDIO_FORMAT"
        )
    
    def _resample(self, waveform: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        """Resample audio to target sample rate."""
        try:
            resampled = librosa.resample(
                waveform,
                orig_sr=orig_sr,
                target_sr=target_sr,
                res_type='soxr_hq'  # Fast high-quality resampling
            )
            logger.debug("Resampled audio", from_sr=orig_sr, to_sr=target_sr)
            return resampled
        except Exception as e:
            raise AudioProcessingError(
                f"Resampling failed: {str(e)}",
                "RESAMPLE_ERROR"
            )
    
    def _normalize(self, waveform: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Normalize audio amplitude to [-1, 1] range."""
        if not self.config.normalize_amplitude:
            return waveform, False
        
        max_val = np.max(np.abs(waveform))
        
        if max_val < 1e-8:
            # Audio is essentially silent
            logger.warning("Audio is nearly silent")
            return waveform, False
        
        if max_val >= 0.99:
            # Already normalized
            return waveform, False
        
        normalized = waveform / max_val * 0.95  # Leave some headroom
        return normalized, True
    
    def _trim_silence(self, waveform: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Trim leading and trailing silence."""
        try:
            # Use librosa's trim function
            trimmed, _ = librosa.effects.trim(
                waveform,
                top_db=abs(self.config.silence_threshold_db)
            )
            
            trimmed_samples = len(waveform) - len(trimmed)
            was_trimmed = trimmed_samples > 0
            
            if was_trimmed:
                logger.debug("Trimmed silence", removed_samples=trimmed_samples)
            
            # Don't return empty audio
            if len(trimmed) < 100:
                logger.warning("Audio too short after trimming, keeping original")
                return waveform, False
            
            return trimmed, was_trimmed
            
        except Exception as e:
            logger.warning("Silence trimming failed, skipping", error=str(e))
            return waveform, False
    
    def _validate_duration(self, duration: float) -> None:
        """Validate audio duration is within acceptable range."""
        if duration < self.config.min_duration_seconds:
            raise AudioProcessingError(
                f"Audio too short: {duration:.2f}s (minimum: {self.config.min_duration_seconds}s)",
                "AUDIO_TOO_SHORT"
            )
        
        if duration > self.config.max_duration_seconds:
            raise AudioProcessingError(
                f"Audio too long: {duration:.2f}s (maximum: {self.config.max_duration_seconds}s)",
                "AUDIO_TOO_LONG"
            )
    
    def _validate_audio_quality(self, waveform: np.ndarray) -> None:
        """Check for corrupted or invalid audio."""
        # Check for NaN or Inf values
        if np.any(np.isnan(waveform)) or np.any(np.isinf(waveform)):
            raise AudioProcessingError(
                "Audio contains invalid values (NaN/Inf)",
                "CORRUPTED_AUDIO"
            )
        
        # Check for completely silent audio
        if np.max(np.abs(waveform)) < 1e-6:
            raise AudioProcessingError(
                "Audio appears to be completely silent",
                "SILENT_AUDIO"
            )
        
        # Check for clipping (excessive clipping indicates issues)
        clip_threshold = 0.999
        clipped_samples = np.sum(np.abs(waveform) > clip_threshold)
        clip_ratio = clipped_samples / len(waveform)
        
        if clip_ratio > 0.1:  # More than 10% clipped
            logger.warning("Significant audio clipping detected", clip_ratio=clip_ratio)


# Singleton instance
audio_preprocessor = AudioPreprocessor()
