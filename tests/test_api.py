"""
Test Suite for Voice Detection API
===================================
Comprehensive tests for all components.
"""

import pytest
import base64
import numpy as np
from unittest.mock import patch, MagicMock
import io

# Test fixtures
@pytest.fixture
def sample_audio_base64():
    """Generate a minimal valid MP3 header for testing."""
    # MP3 frame header (sync word + valid header bytes)
    # This is a minimal MP3 frame header
    mp3_header = bytes([
        0xFF, 0xFB, 0x90, 0x00,  # MP3 sync word + header
    ]) + b'\x00' * 500  # Padding
    
    return base64.b64encode(mp3_header).decode('utf-8')


@pytest.fixture
def mock_waveform():
    """Generate mock audio waveform."""
    # 2 seconds of audio at 16kHz
    sr = 16000
    duration = 2.0
    samples = int(sr * duration)
    
    # Generate realistic-ish audio with some variation
    t = np.linspace(0, duration, samples)
    waveform = (
        0.3 * np.sin(2 * np.pi * 220 * t) +  # Fundamental
        0.1 * np.sin(2 * np.pi * 440 * t) +  # Harmonic
        0.05 * np.random.randn(samples)       # Noise
    )
    
    # Normalize
    waveform = waveform / np.max(np.abs(waveform)) * 0.8
    
    return waveform.astype(np.float32), sr


class TestSchemas:
    """Test Pydantic schemas."""
    
    def test_valid_request(self, sample_audio_base64):
        from app.schemas import VoiceDetectionRequest, Language, AudioFormat
        
        # This should not raise - includes all required fields per problem statement
        request = VoiceDetectionRequest(
            language=Language.ENGLISH,
            audio_format=AudioFormat.MP3,
            audio_base64=sample_audio_base64
        )
        assert request.audio_base64 == sample_audio_base64
        assert request.language == Language.ENGLISH
        assert request.audio_format == AudioFormat.MP3
    
    def test_invalid_base64(self):
        from app.schemas import VoiceDetectionRequest, Language, AudioFormat
        
        with pytest.raises(ValueError):
            VoiceDetectionRequest(
                language=Language.ENGLISH,
                audio_format=AudioFormat.MP3,
                audio_base64="not-valid-base64!!!"
            )
    
    def test_response_schema(self):
        from app.schemas import VoiceDetectionResponse, Classification
        
        # COMPLIANCE: Response must have ONLY classification and confidence
        response = VoiceDetectionResponse(
            classification=Classification.AI_GENERATED,
            confidence=0.85
        )
        
        assert response.classification == Classification.AI_GENERATED
        assert response.confidence == 0.85
        
        # Verify response has exactly 2 fields (strict compliance)
        response_dict = response.model_dump()
        assert set(response_dict.keys()) == {"classification", "confidence"}


class TestFeatureExtraction:
    """Test feature extraction module."""
    
    def test_feature_extractor_initialization(self):
        from app.features import FeatureExtractor
        
        extractor = FeatureExtractor()
        assert extractor is not None
    
    def test_feature_extraction(self, mock_waveform):
        from app.features import FeatureExtractor
        from app.preprocessing import ProcessedAudio
        
        waveform, sr = mock_waveform
        
        processed = ProcessedAudio(
            waveform=waveform,
            sample_rate=sr,
            duration_seconds=len(waveform) / sr,
            original_sample_rate=sr,
            was_normalized=True,
            silence_trimmed=False,
            channels_mixed=False
        )
        
        extractor = FeatureExtractor()
        features = extractor.extract(processed)
        
        # Check that features were extracted
        assert features.spectral_flatness >= 0
        assert features.pitch_jitter >= 0
        assert len(features.mel_spectrogram) > 0


class TestDetection:
    """Test detection tiers."""
    
    def test_tier1_detector(self, mock_waveform):
        from app.detection import Tier1RuleBasedDetector
        from app.features import FeatureExtractor, ExtractedFeatures
        from app.preprocessing import ProcessedAudio
        
        waveform, sr = mock_waveform
        
        processed = ProcessedAudio(
            waveform=waveform,
            sample_rate=sr,
            duration_seconds=len(waveform) / sr,
            original_sample_rate=sr,
            was_normalized=True,
            silence_trimmed=False,
            channels_mixed=False
        )
        
        extractor = FeatureExtractor()
        features = extractor.extract(processed)
        
        detector = Tier1RuleBasedDetector()
        result = detector.detect(features)
        
        assert result.classification is not None
        assert 0 <= result.confidence <= 1
        assert result.tier_name == "forensic_heuristics"
    
    def test_tier2_detector(self, mock_waveform):
        from app.detection import Tier2StatisticalDetector
        from app.features import FeatureExtractor
        from app.preprocessing import ProcessedAudio
        
        waveform, sr = mock_waveform
        
        processed = ProcessedAudio(
            waveform=waveform,
            sample_rate=sr,
            duration_seconds=len(waveform) / sr,
            original_sample_rate=sr,
            was_normalized=True,
            silence_trimmed=False,
            channels_mixed=False
        )
        
        extractor = FeatureExtractor()
        features = extractor.extract(processed)
        
        detector = Tier2StatisticalDetector()
        result = detector.detect(features)
        
        assert result.classification is not None
        assert 0 <= result.confidence <= 1
    
    def test_tier3_detector_mock_mode(self, mock_waveform):
        from app.detection import Tier3MLDetector
        from app.features import FeatureExtractor
        from app.preprocessing import ProcessedAudio
        
        waveform, sr = mock_waveform
        
        processed = ProcessedAudio(
            waveform=waveform,
            sample_rate=sr,
            duration_seconds=len(waveform) / sr,
            original_sample_rate=sr,
            was_normalized=True,
            silence_trimmed=False,
            channels_mixed=False
        )
        
        extractor = FeatureExtractor()
        features = extractor.extract(processed)
        
        detector = Tier3MLDetector()
        assert detector._mock_mode is True
        
        result = detector.detect(features)
        assert result.classification is not None
        assert 0 <= result.confidence <= 1


class TestFusion:
    """Test fusion engine."""
    
    def test_fusion_agreement(self):
        from app.fusion import FusionEngine
        from app.detection import DetectionResult
        from app.features import ExtractedFeatures
        from app.schemas import Classification
        
        # Create mock tier results with agreement
        tier_results = [
            DetectionResult(
                classification=Classification.AI_GENERATED,
                confidence=0.8,
                tier_name="forensic_heuristics",
                active=True,
                reasoning="Test"
            ),
            DetectionResult(
                classification=Classification.AI_GENERATED,
                confidence=0.75,
                tier_name="statistical_anomaly",
                active=True,
                reasoning="Test"
            ),
            DetectionResult(
                classification=Classification.AI_GENERATED,
                confidence=0.7,
                tier_name="neural_network",
                active=True,
                reasoning="Test"
            )
        ]
        
        features = ExtractedFeatures()
        
        engine = FusionEngine()
        result = engine.fuse(tier_results, features, audio_duration=5.0)
        
        assert result.classification == Classification.AI_GENERATED
        assert result.confidence > 0.5
        assert not result.is_conservative  # Full agreement
    
    def test_fusion_disagreement(self):
        from app.fusion import FusionEngine
        from app.detection import DetectionResult
        from app.features import ExtractedFeatures
        from app.schemas import Classification
        
        # Create mock tier results with disagreement
        tier_results = [
            DetectionResult(
                classification=Classification.AI_GENERATED,
                confidence=0.8,
                tier_name="forensic_heuristics",
                active=True,
                reasoning="Test"
            ),
            DetectionResult(
                classification=Classification.HUMAN,
                confidence=0.7,
                tier_name="statistical_anomaly",
                active=True,
                reasoning="Test"
            ),
            DetectionResult(
                classification=Classification.AI_GENERATED,
                confidence=0.6,
                tier_name="neural_network",
                active=True,
                reasoning="Test"
            )
        ]
        
        features = ExtractedFeatures()
        
        engine = FusionEngine()
        result = engine.fuse(tier_results, features, audio_duration=5.0)
        
        # Should still classify as AI (2 vs 1) but with penalty
        assert result.is_conservative  # Disagreement detected


class TestAPI:
    """Test API endpoints."""
    
    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient
        from app.main import app
        return TestClient(app)
    
    def test_health_endpoint(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        
        data = response.json()
        assert data["status"] == "healthy"
        assert "tiers_available" in data
    
    def test_detect_without_auth(self, client, sample_audio_base64):
        response = client.post(
            "/detect-voice",
            json={"audio_base64": sample_audio_base64}
        )
        
        # Should return 401 without API key
        assert response.status_code == 401
    
    def test_detect_with_invalid_key(self, client, sample_audio_base64):
        response = client.post(
            "/detect-voice",
            json={"audio_base64": sample_audio_base64},
            headers={"X-API-Key": "invalid-key"}
        )
        
        assert response.status_code == 401


class TestAuth:
    """Test authentication."""
    
    def test_api_key_validation(self):
        from app.config import settings
        
        # Check that default keys are configured
        assert len(settings.api.api_keys) > 0
        assert "demo-key-12345" in settings.api.api_keys
    
    def test_rate_limiter(self):
        from app.auth import RateLimiter
        
        limiter = RateLimiter(requests_per_minute=5)
        
        # First 5 requests should be allowed
        for i in range(5):
            assert limiter.is_allowed("test-key") is True
        
        # 6th request should be blocked
        assert limiter.is_allowed("test-key") is False
        
        # Different key should still work
        assert limiter.is_allowed("other-key") is True


# Run tests
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
