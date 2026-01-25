"""
Detection Logic Module
======================
Tiered detection strategy with rule-based, statistical, and ML approaches.
Designed to work without training data while still providing reliable results.
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
import structlog

from app.schemas import Classification, TierResult, FeatureArtifact
from app.features import ExtractedFeatures
from app.config import settings

logger = structlog.get_logger(__name__)


@dataclass
class DetectionResult:
    """Result from a detection tier."""
    classification: Classification
    confidence: float
    artifacts: List[FeatureArtifact] = field(default_factory=list)
    tier_name: str = ""
    active: bool = True
    reasoning: str = ""


class DetectionTier(ABC):
    """Abstract base class for detection tiers."""
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Tier name for identification."""
        pass
    
    @property
    @abstractmethod
    def description(self) -> str:
        """Human-readable tier description."""
        pass
    
    @abstractmethod
    def detect(self, features: ExtractedFeatures) -> DetectionResult:
        """Run detection on extracted features."""
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """Check if this tier can run (dependencies met)."""
        pass


class Tier1RuleBasedDetector(DetectionTier):
    """
    Tier 1: Rule-Based Forensic Heuristics
    =======================================
    Always active. Uses acoustic forensics knowledge about AI voice characteristics.
    
    Key signals:
    - Pitch jitter too low (AI voices are unnaturally stable)
    - Shimmer too low (AI amplitude is too consistent)
    - Pause entropy too low (AI pauses are too regular)
    - Spectral flatness anomalies
    - Phase coherence patterns
    """
    
    @property
    def name(self) -> str:
        return "forensic_heuristics"
    
    @property
    def description(self) -> str:
        return "Rule-based forensic analysis using acoustic science"
    
    def is_available(self) -> bool:
        return True  # Always available
    
    def detect(self, features: ExtractedFeatures) -> DetectionResult:
        """Apply forensic heuristics."""
        logger.info("Running Tier 1: Forensic Heuristics")
        
        config = settings.detection
        artifacts = []
        ai_signals = 0
        human_signals = 0
        total_weight = 0
        
        # Check 1: Pitch Jitter (weight: 2.0)
        if "pitch" not in features.failed_features:
            weight = 2.0
            total_weight += weight
            
            jitter_threshold = config.pitch_jitter_threshold
            is_ai_like = features.pitch_jitter < jitter_threshold
            
            artifact = FeatureArtifact(
                name="pitch_jitter",
                value=features.pitch_jitter,
                threshold=jitter_threshold,
                indicates=Classification.AI_GENERATED if is_ai_like else Classification.HUMAN,
                significance="High" if abs(features.pitch_jitter - jitter_threshold) > 0.005 else "Medium"
            )
            artifacts.append(artifact)
            
            if is_ai_like:
                ai_signals += weight
            else:
                human_signals += weight
        
        # Check 2: Shimmer (weight: 1.5)
        if "pitch" not in features.failed_features:
            weight = 1.5
            total_weight += weight
            
            shimmer_threshold = config.shimmer_threshold
            is_ai_like = features.shimmer < shimmer_threshold
            
            artifact = FeatureArtifact(
                name="shimmer",
                value=features.shimmer,
                threshold=shimmer_threshold,
                indicates=Classification.AI_GENERATED if is_ai_like else Classification.HUMAN,
                significance="High" if abs(features.shimmer - shimmer_threshold) > 0.01 else "Medium"
            )
            artifacts.append(artifact)
            
            if is_ai_like:
                ai_signals += weight
            else:
                human_signals += weight
        
        # Check 3: Pause Entropy (weight: 1.5)
        if "temporal" not in features.failed_features and len(features.pause_durations) > 2:
            weight = 1.5
            total_weight += weight
            
            entropy_threshold = config.pause_entropy_threshold
            is_ai_like = features.pause_entropy < entropy_threshold
            
            artifact = FeatureArtifact(
                name="pause_entropy",
                value=features.pause_entropy,
                threshold=entropy_threshold,
                indicates=Classification.AI_GENERATED if is_ai_like else Classification.HUMAN,
                significance="High" if abs(features.pause_entropy - entropy_threshold) > 0.3 else "Medium"
            )
            artifacts.append(artifact)
            
            if is_ai_like:
                ai_signals += weight
            else:
                human_signals += weight
        
        # Check 4: Spectral Flatness (weight: 1.5)
        if "spectral" not in features.failed_features:
            weight = 1.5
            total_weight += weight
            
            flatness_threshold = config.spectral_flatness_threshold
            # AI voices tend to be MORE tonal (lower flatness) but some are TOO flat
            is_ai_like = features.spectral_flatness < flatness_threshold * 0.5 or features.spectral_flatness > 0.4
            
            artifact = FeatureArtifact(
                name="spectral_flatness",
                value=features.spectral_flatness,
                threshold=flatness_threshold,
                indicates=Classification.AI_GENERATED if is_ai_like else Classification.HUMAN,
                significance="Medium"
            )
            artifacts.append(artifact)
            
            if is_ai_like:
                ai_signals += weight
            else:
                human_signals += weight
        
        # Check 5: Phase Coherence (weight: 1.0)
        if "phase" not in features.failed_features:
            weight = 1.0
            total_weight += weight
            
            # Unnaturally high phase coherence suggests synthesis
            coherence_threshold = 0.85
            is_ai_like = features.phase_coherence > coherence_threshold
            
            artifact = FeatureArtifact(
                name="phase_coherence",
                value=features.phase_coherence,
                threshold=coherence_threshold,
                indicates=Classification.AI_GENERATED if is_ai_like else Classification.HUMAN,
                significance="Medium" if is_ai_like else "Low"
            )
            artifacts.append(artifact)
            
            if is_ai_like:
                ai_signals += weight
            else:
                human_signals += weight
        
        # Check 6: Pitch Variation (weight: 1.5)
        if "pitch" not in features.failed_features and features.pitch_mean > 0:
            weight = 1.5
            total_weight += weight
            
            # Coefficient of variation for pitch
            pitch_cv = features.pitch_std / features.pitch_mean if features.pitch_mean > 0 else 0
            cv_threshold = 0.08  # Human speech typically has CV > 0.1
            is_ai_like = pitch_cv < cv_threshold
            
            artifact = FeatureArtifact(
                name="pitch_variation_cv",
                value=pitch_cv,
                threshold=cv_threshold,
                indicates=Classification.AI_GENERATED if is_ai_like else Classification.HUMAN,
                significance="High" if pitch_cv < cv_threshold * 0.5 else "Medium"
            )
            artifacts.append(artifact)
            
            if is_ai_like:
                ai_signals += weight
            else:
                human_signals += weight
        
        # Calculate final classification and confidence
        if total_weight == 0:
            # No features available - return uncertain
            return DetectionResult(
                classification=Classification.HUMAN,
                confidence=0.5,
                artifacts=artifacts,
                tier_name=self.name,
                active=True,
                reasoning="Insufficient features for forensic analysis"
            )
        
        ai_ratio = ai_signals / total_weight
        
        # Classification based on majority of signals
        if ai_ratio > 0.5:
            classification = Classification.AI_GENERATED
            # Confidence scales with signal strength
            raw_confidence = 0.5 + (ai_ratio - 0.5) * 0.8
        else:
            classification = Classification.HUMAN
            raw_confidence = 0.5 + (0.5 - ai_ratio) * 0.8
        
        # Cap confidence based on number of artifacts
        artifact_factor = min(len(artifacts) / 5, 1.0)
        confidence = raw_confidence * (0.6 + 0.4 * artifact_factor)
        
        return DetectionResult(
            classification=classification,
            confidence=min(max(confidence, 0.1), 0.95),
            artifacts=artifacts,
            tier_name=self.name,
            active=True,
            reasoning=f"Forensic analysis: {ai_signals:.1f}/{total_weight:.1f} AI signals detected"
        )


class Tier2StatisticalDetector(DetectionTier):
    """
    Tier 2: Lightweight Statistical Anomaly Detection
    ==================================================
    Uses statistical methods to detect anomalous patterns.
    No training data required - uses domain knowledge of expected distributions.
    """
    
    @property
    def name(self) -> str:
        return "statistical_anomaly"
    
    @property
    def description(self) -> str:
        return "Statistical anomaly detection using distribution analysis"
    
    def is_available(self) -> bool:
        return True
    
    def detect(self, features: ExtractedFeatures) -> DetectionResult:
        """Run statistical anomaly detection."""
        logger.info("Running Tier 2: Statistical Anomaly Detection")
        
        artifacts = []
        anomaly_scores = []
        
        # Analyze CQCC distribution
        if "cqcc" not in features.failed_features and len(features.cqcc_mean) > 0:
            cqcc_analysis = self._analyze_cqcc_distribution(features)
            anomaly_scores.append(cqcc_analysis["score"])
            artifacts.extend(cqcc_analysis["artifacts"])
        
        # Analyze temporal consistency
        if "temporal" not in features.failed_features:
            temporal_analysis = self._analyze_temporal_consistency(features)
            anomaly_scores.append(temporal_analysis["score"])
            artifacts.extend(temporal_analysis["artifacts"])
        
        # Analyze spectral consistency
        if "spectral" not in features.failed_features:
            spectral_analysis = self._analyze_spectral_consistency(features)
            anomaly_scores.append(spectral_analysis["score"])
            artifacts.extend(spectral_analysis["artifacts"])
        
        # Analyze waveform statistics
        if "statistical" not in features.failed_features:
            stats_analysis = self._analyze_waveform_statistics(features)
            anomaly_scores.append(stats_analysis["score"])
            artifacts.extend(stats_analysis["artifacts"])
        
        if not anomaly_scores:
            return DetectionResult(
                classification=Classification.HUMAN,
                confidence=0.5,
                artifacts=artifacts,
                tier_name=self.name,
                active=True,
                reasoning="Insufficient data for statistical analysis"
            )
        
        # Aggregate anomaly scores
        mean_anomaly = np.mean(anomaly_scores)
        
        # Higher anomaly score = more likely AI
        if mean_anomaly > 0.5:
            classification = Classification.AI_GENERATED
            confidence = 0.5 + (mean_anomaly - 0.5) * 0.7
        else:
            classification = Classification.HUMAN
            confidence = 0.5 + (0.5 - mean_anomaly) * 0.7
        
        return DetectionResult(
            classification=classification,
            confidence=min(max(confidence, 0.15), 0.9),
            artifacts=artifacts,
            tier_name=self.name,
            active=True,
            reasoning=f"Statistical anomaly score: {mean_anomaly:.3f}"
        )
    
    def _analyze_cqcc_distribution(self, features: ExtractedFeatures) -> Dict:
        """Analyze CQCC coefficient distribution for anomalies."""
        artifacts = []
        
        # Human speech CQCCs typically follow certain patterns
        cqcc_std_mean = np.mean(features.cqcc_std)
        
        # AI voices often have lower CQCC variance (too consistent)
        expected_std = 2.5
        std_ratio = cqcc_std_mean / expected_std
        
        is_anomalous = std_ratio < 0.6 or std_ratio > 1.8
        anomaly_score = 1.0 - min(abs(1.0 - std_ratio), 1.0)
        
        artifacts.append(FeatureArtifact(
            name="cqcc_std_ratio",
            value=std_ratio,
            threshold=1.0,
            indicates=Classification.AI_GENERATED if is_anomalous else Classification.HUMAN,
            significance="Medium"
        ))
        
        return {"score": anomaly_score if is_anomalous else 1 - anomaly_score, "artifacts": artifacts}
    
    def _analyze_temporal_consistency(self, features: ExtractedFeatures) -> Dict:
        """Analyze temporal patterns for unnatural regularity."""
        artifacts = []
        
        if len(features.pause_durations) < 3:
            return {"score": 0.5, "artifacts": []}
        
        pauses = np.array(features.pause_durations)
        
        # Coefficient of variation for pauses
        pause_cv = np.std(pauses) / (np.mean(pauses) + 1e-8)
        
        # Human pauses are typically more variable (CV > 0.3)
        # AI pauses tend to be more regular (CV < 0.2)
        is_too_regular = pause_cv < 0.25
        
        artifacts.append(FeatureArtifact(
            name="pause_cv",
            value=float(pause_cv),
            threshold=0.25,
            indicates=Classification.AI_GENERATED if is_too_regular else Classification.HUMAN,
            significance="Medium"
        ))
        
        anomaly_score = max(0, 0.5 - pause_cv) * 2 if is_too_regular else 0.3
        
        return {"score": anomaly_score, "artifacts": artifacts}
    
    def _analyze_spectral_consistency(self, features: ExtractedFeatures) -> Dict:
        """Analyze spectral feature consistency."""
        artifacts = []
        
        # Spectral centroid coefficient of variation
        if features.spectral_centroid_mean > 0:
            centroid_cv = features.spectral_centroid_std / features.spectral_centroid_mean
            
            # Human speech has natural centroid variation
            is_too_stable = centroid_cv < 0.15
            
            artifacts.append(FeatureArtifact(
                name="spectral_centroid_cv",
                value=float(centroid_cv),
                threshold=0.15,
                indicates=Classification.AI_GENERATED if is_too_stable else Classification.HUMAN,
                significance="Low"
            ))
            
            anomaly_score = 0.6 if is_too_stable else 0.3
        else:
            anomaly_score = 0.5
        
        return {"score": anomaly_score, "artifacts": artifacts}
    
    def _analyze_waveform_statistics(self, features: ExtractedFeatures) -> Dict:
        """Analyze waveform distribution statistics."""
        artifacts = []
        
        # Human speech typically has mild positive kurtosis (2-4)
        # and slight negative skewness
        kurtosis = features.kurtosis
        skewness = features.skewness
        
        # Check for unnatural distribution
        kurtosis_anomaly = abs(kurtosis - 3.0) > 5.0  # Excess kurtosis far from normal
        skewness_anomaly = abs(skewness) > 1.5
        
        artifacts.append(FeatureArtifact(
            name="kurtosis",
            value=float(kurtosis),
            threshold=3.0,
            indicates=Classification.AI_GENERATED if kurtosis_anomaly else Classification.HUMAN,
            significance="Low"
        ))
        
        anomaly_score = 0.6 if (kurtosis_anomaly or skewness_anomaly) else 0.35
        
        return {"score": anomaly_score, "artifacts": artifacts}


class Tier3MLDetector(DetectionTier):
    """
    Tier 3: CNN + BiLSTM Model (Mock Implementation)
    =================================================
    In production, this would load trained weights.
    For hackathon, uses mock weights with realistic behavior.
    Designed to gracefully degrade when model is unavailable.
    """
    
    def __init__(self):
        self._model_loaded = False
        self._mock_mode = True
        self._load_model()
    
    @property
    def name(self) -> str:
        return "neural_network"
    
    @property
    def description(self) -> str:
        return "CNN + BiLSTM deep learning model"
    
    def is_available(self) -> bool:
        return self._model_loaded or self._mock_mode
    
    def _load_model(self) -> None:
        """Attempt to load model weights, fall back to mock mode."""
        try:
            # In production, this would load actual weights
            # For hackathon, we use mock mode
            logger.info("Loading neural network model (mock mode)")
            self._model_loaded = True
            self._mock_mode = True
        except Exception as e:
            logger.warning("Model loading failed, using mock mode", error=str(e))
            self._mock_mode = True
    
    def detect(self, features: ExtractedFeatures) -> DetectionResult:
        """Run neural network detection (or mock)."""
        logger.info("Running Tier 3: Neural Network Detection (Mock)")
        
        if not self.is_available():
            return DetectionResult(
                classification=Classification.HUMAN,
                confidence=0.5,
                artifacts=[],
                tier_name=self.name,
                active=False,
                reasoning="Neural network model unavailable"
            )
        
        # Mock implementation: use a heuristic combination of features
        # to simulate what a trained model might output
        return self._mock_inference(features)
    
    def _mock_inference(self, features: ExtractedFeatures) -> DetectionResult:
        """
        Mock neural network inference.
        Uses a weighted combination of normalized features to simulate model output.
        This approach provides consistent, explainable results without trained weights.
        """
        artifacts = []
        
        # Simulate neural network scoring based on multiple features
        scores = []
        
        # Feature 1: Mel spectrogram statistics (simulated CNN analysis)
        # mel_spectrogram is now [mean, std] summary for memory efficiency
        if len(features.mel_spectrogram) >= 2:
            mel_mean = features.mel_spectrogram[0]
            mel_std = features.mel_spectrogram[1]
            mel_flatness = float(mel_std)  # Use std as flatness proxy
            # Lower variance in mel bands suggests AI generation
            mel_score = 1.0 / (1.0 + np.exp(-(15 - mel_flatness) / 3))
            scores.append(("mel_analysis", mel_score, 0.3))
            
            artifacts.append(FeatureArtifact(
                name="mel_band_variance",
                value=float(mel_flatness),
                threshold=15.0,
                indicates=Classification.AI_GENERATED if mel_score > 0.5 else Classification.HUMAN,
                significance="Medium"
            ))
        
        # Feature 2: Temporal dynamics (simulated BiLSTM analysis)
        if features.speech_rate > 0:
            # Unnatural speech rates
            rate_score = 1.0 - abs(features.speech_rate - 4.0) / 4.0
            rate_score = max(0, min(1, rate_score))
            scores.append(("temporal_dynamics", 1 - rate_score, 0.25))
        
        # Feature 3: HNR analysis
        if features.harmonics_to_noise_ratio != 0:
            # Unnaturally high HNR suggests AI
            hnr_normalized = min(features.harmonics_to_noise_ratio / 30, 1.0)
            hnr_score = hnr_normalized if features.harmonics_to_noise_ratio > 20 else 0.3
            scores.append(("hnr_analysis", hnr_score, 0.25))
            
            artifacts.append(FeatureArtifact(
                name="hnr",
                value=float(features.harmonics_to_noise_ratio),
                threshold=20.0,
                indicates=Classification.AI_GENERATED if hnr_score > 0.5 else Classification.HUMAN,
                significance="Medium"
            ))
        
        # Feature 4: Combined micro-variation analysis
        if "pitch" not in features.failed_features:
            micro_var = (features.pitch_jitter + features.shimmer) / 2
            micro_score = 1.0 / (1.0 + np.exp((micro_var - 0.02) * 100))
            scores.append(("micro_variation", micro_score, 0.2))
        
        if not scores:
            return DetectionResult(
                classification=Classification.HUMAN,
                confidence=0.5,
                artifacts=artifacts,
                tier_name=self.name,
                active=True,
                reasoning="Insufficient features for neural analysis"
            )
        
        # Weighted average of scores
        total_weight = sum(w for _, _, w in scores)
        weighted_score = sum(s * w for _, s, w in scores) / total_weight
        
        # Clamp score to valid range (deterministic, no randomness)
        weighted_score = max(0.1, min(0.9, weighted_score))
        
        if weighted_score > 0.5:
            classification = Classification.AI_GENERATED
            confidence = 0.5 + (weighted_score - 0.5) * 0.6  # Conservative scaling
        else:
            classification = Classification.HUMAN
            confidence = 0.5 + (0.5 - weighted_score) * 0.6
        
        return DetectionResult(
            classification=classification,
            confidence=confidence,
            artifacts=artifacts,
            tier_name=self.name,
            active=True,
            reasoning=f"Neural network score: {weighted_score:.3f} (mock mode)"
        )


class DetectionEngine:
    """
    Main detection engine orchestrating all tiers.
    """
    
    def __init__(self):
        self.tiers: List[DetectionTier] = [
            Tier1RuleBasedDetector(),
            Tier2StatisticalDetector(),
            Tier3MLDetector(),
        ]
    
    def get_available_tiers(self) -> List[str]:
        """Get list of available tier names."""
        return [tier.name for tier in self.tiers if tier.is_available()]
    
    def run_all_tiers(self, features: ExtractedFeatures) -> List[DetectionResult]:
        """Run detection on all available tiers."""
        results = []
        
        for tier in self.tiers:
            if tier.is_available():
                try:
                    result = tier.detect(features)
                    results.append(result)
                    logger.info(
                        f"Tier {tier.name} complete",
                        classification=result.classification.value,
                        confidence=result.confidence
                    )
                except Exception as e:
                    logger.error(f"Tier {tier.name} failed", error=str(e))
                    results.append(DetectionResult(
                        classification=Classification.HUMAN,
                        confidence=0.5,
                        artifacts=[],
                        tier_name=tier.name,
                        active=False,
                        reasoning=f"Tier failed: {str(e)}"
                    ))
            else:
                results.append(DetectionResult(
                    classification=Classification.HUMAN,
                    confidence=0.5,
                    artifacts=[],
                    tier_name=tier.name,
                    active=False,
                    reasoning="Tier not available"
                ))
        
        return results


# Singleton instance
detection_engine = DetectionEngine()
