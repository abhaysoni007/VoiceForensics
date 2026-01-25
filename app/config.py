"""
Configuration Management
========================
Centralized configuration with environment variable support and sensible defaults.
"""

import os
from typing import Optional
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()


class AudioConfig(BaseModel):
    """Audio processing configuration - optimized for low memory."""
    target_sample_rate: int = Field(default=8000, description="Target sample rate (reduced for memory)")
    min_duration_seconds: float = Field(default=0.5, description="Minimum audio duration")
    max_duration_seconds: float = Field(default=300.0, description="Maximum audio duration (5 min)")
    silence_threshold_db: float = Field(default=-40.0, description="Silence detection threshold")
    normalize_amplitude: bool = Field(default=True, description="Whether to normalize audio amplitude")


class FeatureConfig(BaseModel):
    """Feature extraction configuration - aggressively optimized for 512MB limit."""
    n_mels: int = Field(default=32, description="Number of mel bands (minimal)")
    n_fft: int = Field(default=512, description="FFT window size (minimal)")
    hop_length: int = Field(default=256, description="Hop length for STFT")
    n_mfcc: int = Field(default=10, description="Number of MFCCs (minimal)")
    n_cqcc: int = Field(default=10, description="Number of CQCCs (minimal)")


class DetectionConfig(BaseModel):
    """Detection thresholds and tuning parameters."""
    # Tier weights for fusion
    tier1_weight: float = Field(default=0.35, description="Weight for rule-based forensics")
    tier2_weight: float = Field(default=0.35, description="Weight for statistical detection")
    tier3_weight: float = Field(default=0.30, description="Weight for ML model")
    
    # Confidence boundaries (conservative approach)
    min_confidence: float = Field(default=0.15, description="Minimum confidence floor")
    max_confidence: float = Field(default=0.92, description="Maximum confidence ceiling")
    conflict_penalty: float = Field(default=0.15, description="Confidence penalty when tiers disagree")
    
    # Forensic thresholds
    spectral_flatness_threshold: float = Field(default=0.12, description="AI voice tends to have lower spectral flatness")
    pitch_jitter_threshold: float = Field(default=0.015, description="Human voices have higher jitter")
    shimmer_threshold: float = Field(default=0.035, description="Human voices have higher shimmer")
    pause_entropy_threshold: float = Field(default=1.8, description="AI pauses tend to be more regular")


class APIConfig(BaseModel):
    """API configuration."""
    api_key_header: str = Field(default="X-API-Key", description="API key header name")
    api_keys: list[str] = Field(default_factory=list, description="Valid API keys")
    rate_limit_per_minute: int = Field(default=60, description="Rate limit per API key")
    max_request_size_mb: float = Field(default=25.0, description="Maximum request size in MB")


class Settings(BaseModel):
    """Global application settings."""
    app_name: str = Field(default="Voice Forensics API", description="Application name")
    app_version: str = Field(default="1.0.0", description="Application version")
    debug: bool = Field(default=False, description="Debug mode")
    log_level: str = Field(default="INFO", description="Logging level")
    
    audio: AudioConfig = Field(default_factory=AudioConfig)
    features: FeatureConfig = Field(default_factory=FeatureConfig)
    detection: DetectionConfig = Field(default_factory=DetectionConfig)
    api: APIConfig = Field(default_factory=APIConfig)

    @classmethod
    def from_env(cls) -> "Settings":
        """Load settings from environment variables."""
        api_keys_raw = os.getenv("API_KEYS", "demo-key-12345,hackathon-eval-key")
        api_keys = [k.strip() for k in api_keys_raw.split(",") if k.strip()]
        
        return cls(
            debug=os.getenv("DEBUG", "false").lower() == "true",
            log_level=os.getenv("LOG_LEVEL", "INFO"),
            api=APIConfig(
                api_keys=api_keys,
                api_key_header=os.getenv("API_KEY_HEADER", "X-API-Key"),
            )
        )


# Global settings instance
settings = Settings.from_env()
