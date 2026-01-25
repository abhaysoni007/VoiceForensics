"""
Schema Definitions
==================
Pydantic models for strict API request/response validation.
"""

from enum import Enum
from typing import Optional, List
from pydantic import BaseModel, Field, field_validator
import base64


class Classification(str, Enum):
    """Voice classification result."""
    AI_GENERATED = "AI_GENERATED"
    HUMAN = "HUMAN"


class Language(str, Enum):
    """Supported languages for voice detection."""
    TAMIL = "tamil"
    ENGLISH = "english"
    HINDI = "hindi"
    MALAYALAM = "malayalam"
    TELUGU = "telugu"


class AudioFormat(str, Enum):
    """Supported audio formats."""
    MP3 = "mp3"


class VoiceDetectionRequest(BaseModel):
    """Request schema for voice detection endpoint."""
    language: Language = Field(
        ...,
        description="Language of the audio: tamil, english, hindi, malayalam, or telugu"
    )
    audio_format: AudioFormat = Field(
        ...,
        alias="audioFormat",
        description="Audio format: mp3"
    )
    audio_base64: str = Field(
        ...,
        alias="audioBase64",
        description="Base64-encoded MP3 audio data",
        min_length=100,  # Minimum viable audio
    )
    
    model_config = {
        "populate_by_name": True,  # Accept both snake_case and camelCase
    }
    
    @field_validator('audio_base64')
    @classmethod
    def validate_base64(cls, v: str) -> str:
        """Validate that the input is valid base64-encoded MP3."""
        try:
            # Do NOT strip data URL prefix - require raw Base64 only
            if v.startswith('data:'):
                raise ValueError("Raw Base64 string required, not data URI")
            
            # Validate base64 encoding
            decoded = base64.b64decode(v, validate=True)
            
            if len(decoded) < 100:
                raise ValueError("Audio data too small to be valid")
            
            # Check for MP3 magic bytes (ID3 or sync word) - MP3 ONLY per problem statement
            is_mp3 = (
                decoded[:3] == b'ID3' or  # ID3v2 tag
                decoded[:2] == b'\xff\xfb' or  # MP3 sync word
                decoded[:2] == b'\xff\xfa' or
                decoded[:2] == b'\xff\xf3' or
                decoded[:2] == b'\xff\xf2'
            )
            
            if not is_mp3:
                raise ValueError("Audio must be valid MP3 format")
            
            return v
        except Exception as e:
            raise ValueError(f"Invalid base64-encoded audio: {str(e)}")


class FeatureArtifact(BaseModel):
    """Individual detected feature artifact."""
    name: str = Field(..., description="Feature name")
    value: float = Field(..., description="Measured value")
    threshold: float = Field(..., description="Detection threshold")
    indicates: Classification = Field(..., description="What this feature suggests")
    significance: str = Field(..., description="Low, Medium, or High")


class TierResult(BaseModel):
    """Result from a single detection tier."""
    tier_name: str = Field(..., description="Name of the detection tier")
    classification: Classification = Field(..., description="Tier's classification")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Tier confidence")
    artifacts: List[FeatureArtifact] = Field(default_factory=list)
    active: bool = Field(default=True, description="Whether this tier was active")


class VoiceDetectionResponse(BaseModel):
    """Response schema for voice detection endpoint (strict output format)."""
    classification: Classification = Field(
        ...,
        description="Final classification: AI_GENERATED or HUMAN"
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence score from 0.0 to 1.0"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "classification": "AI_GENERATED",
                "confidence": 0.78
            }
        }


class ErrorResponse(BaseModel):
    """Error response schema."""
    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Human-readable error message")
    details: Optional[dict] = Field(default=None, description="Additional error details")
    
    class Config:
        json_schema_extra = {
            "example": {
                "error": "INVALID_AUDIO",
                "message": "The provided audio file is corrupted or in an unsupported format",
                "details": {"supported_formats": ["mp3"]}
            }
        }


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = Field(default="healthy")
    version: str
    tiers_available: List[str]
