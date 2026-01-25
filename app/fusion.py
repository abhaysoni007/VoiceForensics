"""
Fusion & Explainability Engine
==============================
Conservative decision fusion across tiers with human-readable explanations.
Implements careful confidence calibration and conflict resolution.
"""

from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import numpy as np
import structlog

from app.schemas import Classification, TierResult, FeatureArtifact, VoiceDetectionResponse
from app.detection import DetectionResult
from app.features import ExtractedFeatures
from app.config import settings

logger = structlog.get_logger(__name__)


# Explanation templates for different scenarios
EXPLANATION_TEMPLATES = {
    "strong_ai": (
        "Analysis strongly indicates AI-generated speech. "
        "Key findings: {artifacts}. "
        "Multiple detection methods agree with high confidence. "
        "{conservative_note}"
    ),
    "moderate_ai": (
        "Analysis suggests AI-generated speech with moderate confidence. "
        "Detected artifacts: {artifacts}. "
        "Some indicators are consistent with synthetic voice generation. "
        "{conservative_note}"
    ),
    "weak_ai": (
        "Analysis tentatively suggests AI-generated speech. "
        "Observed: {artifacts}. "
        "Confidence is limited due to {limitation_reason}. "
        "{conservative_note}"
    ),
    "strong_human": (
        "Analysis indicates natural human speech. "
        "The audio exhibits typical human voice characteristics: {artifacts}. "
        "Natural micro-variations in pitch and amplitude are present. "
        "{conservative_note}"
    ),
    "moderate_human": (
        "Analysis suggests natural human speech with moderate confidence. "
        "Observed characteristics: {artifacts}. "
        "Voice patterns are consistent with natural speech production. "
        "{conservative_note}"
    ),
    "weak_human": (
        "Analysis tentatively suggests human speech, but confidence is limited. "
        "Observations: {artifacts}. "
        "{limitation_reason}. "
        "{conservative_note}"
    ),
    "uncertain": (
        "Analysis is inconclusive. "
        "Conflicting signals detected: {artifacts}. "
        "The audio may have characteristics of both AI and human speech, "
        "or the audio quality limits definitive classification. "
        "Result should be treated with caution."
    )
}

# Human-readable artifact descriptions
ARTIFACT_DESCRIPTIONS = {
    "pitch_jitter": {
        Classification.AI_GENERATED: "pitch is unnaturally stable (jitter={value:.4f}, below human norm of {threshold:.4f})",
        Classification.HUMAN: "natural pitch variations detected (jitter={value:.4f})"
    },
    "shimmer": {
        Classification.AI_GENERATED: "amplitude variation is too consistent (shimmer={value:.4f}, below {threshold:.4f})",
        Classification.HUMAN: "normal amplitude fluctuations present (shimmer={value:.4f})"
    },
    "pause_entropy": {
        Classification.AI_GENERATED: "pause patterns are unnaturally regular (entropy={value:.2f}, below {threshold:.2f})",
        Classification.HUMAN: "natural pause rhythm detected (entropy={value:.2f})"
    },
    "spectral_flatness": {
        Classification.AI_GENERATED: "spectral characteristics indicate synthetic generation (flatness={value:.4f})",
        Classification.HUMAN: "natural spectral profile observed (flatness={value:.4f})"
    },
    "phase_coherence": {
        Classification.AI_GENERATED: "phase patterns suggest digital synthesis (coherence={value:.3f})",
        Classification.HUMAN: "natural phase variations present (coherence={value:.3f})"
    },
    "pitch_variation_cv": {
        Classification.AI_GENERATED: "pitch variation is too uniform (CV={value:.4f}, below {threshold:.4f})",
        Classification.HUMAN: "healthy pitch modulation detected (CV={value:.4f})"
    },
    "pause_cv": {
        Classification.AI_GENERATED: "pause timing is mechanically regular (CV={value:.3f})",
        Classification.HUMAN: "natural pause variation observed (CV={value:.3f})"
    },
    "hnr": {
        Classification.AI_GENERATED: "harmonics-to-noise ratio is unnaturally high (HNR={value:.1f}dB)",
        Classification.HUMAN: "natural noise floor present in voice (HNR={value:.1f}dB)"
    },
    "mel_band_variance": {
        Classification.AI_GENERATED: "mel spectrogram shows synthetic patterns",
        Classification.HUMAN: "natural mel spectrogram characteristics"
    },
    "cqcc_std_ratio": {
        Classification.AI_GENERATED: "CQCC distribution shows synthetic patterns",
        Classification.HUMAN: "CQCC features consistent with human voice"
    },
    "kurtosis": {
        Classification.AI_GENERATED: "waveform distribution is anomalous (kurtosis={value:.2f})",
        Classification.HUMAN: "normal waveform statistics observed"
    },
    "spectral_centroid_cv": {
        Classification.AI_GENERATED: "spectral center is unnaturally stable",
        Classification.HUMAN: "natural spectral variation detected"
    }
}


@dataclass
class FusionResult:
    """Result from fusion engine."""
    classification: Classification
    confidence: float
    explanation: str
    tier_results: List[TierResult]
    decision_factors: List[str]
    is_conservative: bool


class FusionEngine:
    """
    Conservative decision fusion engine.
    
    Design principles:
    1. Prefer agreement across tiers
    2. Cap confidence when signals conflict
    3. Never output extreme confidence from single signal
    4. Provide clear, forensic-level explanations
    """
    
    def __init__(self):
        self.config = settings.detection
    
    def fuse(
        self, 
        tier_results: List[DetectionResult],
        features: ExtractedFeatures,
        audio_duration: float
    ) -> FusionResult:
        """
        Fuse results from all tiers into final decision.
        
        Args:
            tier_results: Results from each detection tier
            features: Extracted audio features (for explanation context)
            audio_duration: Duration of analyzed audio
            
        Returns:
            FusionResult with final classification, confidence, and explanation
        """
        logger.info("Starting decision fusion")
        
        # Filter to active tiers
        active_results = [r for r in tier_results if r.active]
        
        if not active_results:
            return self._create_fallback_result(tier_results)
        
        # Step 1: Check tier agreement
        agreement_info = self._analyze_agreement(active_results)
        
        # Step 2: Calculate weighted confidence
        weighted_result = self._calculate_weighted_decision(active_results)
        
        # Step 3: Apply conflict penalties
        final_classification, final_confidence = self._apply_conflict_resolution(
            weighted_result,
            agreement_info
        )
        
        # Step 4: Apply confidence bounds
        final_confidence = self._apply_confidence_bounds(
            final_confidence,
            agreement_info,
            audio_duration,
            features
        )
        
        # Step 5: Generate explanation
        explanation, decision_factors = self._generate_explanation(
            final_classification,
            final_confidence,
            tier_results,
            agreement_info,
            audio_duration
        )
        
        # Step 6: Create tier result summaries
        tier_summaries = self._create_tier_summaries(tier_results)
        
        result = FusionResult(
            classification=final_classification,
            confidence=final_confidence,
            explanation=explanation,
            tier_results=tier_summaries,
            decision_factors=decision_factors,
            is_conservative=not agreement_info["full_agreement"]
        )
        
        logger.info(
            "Fusion complete",
            classification=final_classification.value,
            confidence=final_confidence,
            conservative=result.is_conservative
        )
        
        return result
    
    def _analyze_agreement(self, results: List[DetectionResult]) -> Dict:
        """Analyze agreement between tier classifications."""
        ai_votes = sum(1 for r in results if r.classification == Classification.AI_GENERATED)
        human_votes = sum(1 for r in results if r.classification == Classification.HUMAN)
        total = len(results)
        
        # High-confidence votes (confidence > 0.65)
        high_conf_ai = sum(1 for r in results 
                         if r.classification == Classification.AI_GENERATED and r.confidence > 0.65)
        high_conf_human = sum(1 for r in results 
                             if r.classification == Classification.HUMAN and r.confidence > 0.65)
        
        full_agreement = ai_votes == total or human_votes == total
        majority_classification = Classification.AI_GENERATED if ai_votes > human_votes else Classification.HUMAN
        agreement_ratio = max(ai_votes, human_votes) / total if total > 0 else 0
        
        return {
            "ai_votes": ai_votes,
            "human_votes": human_votes,
            "total": total,
            "full_agreement": full_agreement,
            "majority_classification": majority_classification,
            "agreement_ratio": agreement_ratio,
            "high_conf_ai": high_conf_ai,
            "high_conf_human": high_conf_human,
            "has_conflict": ai_votes > 0 and human_votes > 0
        }
    
    def _calculate_weighted_decision(self, results: List[DetectionResult]) -> Dict:
        """Calculate weighted classification decision."""
        weights = {
            "forensic_heuristics": self.config.tier1_weight,
            "statistical_anomaly": self.config.tier2_weight,
            "neural_network": self.config.tier3_weight
        }
        
        ai_score = 0.0
        human_score = 0.0
        total_weight = 0.0
        
        for result in results:
            weight = weights.get(result.tier_name, 0.33)
            total_weight += weight
            
            if result.classification == Classification.AI_GENERATED:
                ai_score += weight * result.confidence
            else:
                human_score += weight * result.confidence
        
        if total_weight == 0:
            return {"classification": Classification.HUMAN, "raw_confidence": 0.5}
        
        ai_score /= total_weight
        human_score /= total_weight
        
        if ai_score > human_score:
            return {
                "classification": Classification.AI_GENERATED,
                "raw_confidence": 0.5 + (ai_score - human_score) / 2
            }
        else:
            return {
                "classification": Classification.HUMAN,
                "raw_confidence": 0.5 + (human_score - ai_score) / 2
            }
    
    def _apply_conflict_resolution(
        self, 
        weighted_result: Dict,
        agreement_info: Dict
    ) -> Tuple[Classification, float]:
        """Apply penalties when tiers disagree."""
        classification = weighted_result["classification"]
        confidence = weighted_result["raw_confidence"]
        
        if agreement_info["has_conflict"]:
            # Apply penalty proportional to disagreement
            disagreement_ratio = 1 - agreement_info["agreement_ratio"]
            penalty = self.config.conflict_penalty * disagreement_ratio
            confidence -= penalty
            
            logger.debug(
                "Applied conflict penalty",
                penalty=penalty,
                disagreement_ratio=disagreement_ratio
            )
            
            # If very close, favor majority of high-confidence votes
            if agreement_info["high_conf_ai"] > agreement_info["high_conf_human"]:
                if classification == Classification.HUMAN:
                    confidence *= 0.85  # Reduce confidence in minority position
            elif agreement_info["high_conf_human"] > agreement_info["high_conf_ai"]:
                if classification == Classification.AI_GENERATED:
                    confidence *= 0.85
        
        return classification, max(confidence, 0.1)
    
    def _apply_confidence_bounds(
        self,
        confidence: float,
        agreement_info: Dict,
        audio_duration: float,
        features: ExtractedFeatures
    ) -> float:
        """Apply confidence bounds based on data quality and agreement."""
        min_conf = self.config.min_confidence
        max_conf = self.config.max_confidence
        
        # Reduce max confidence if not full agreement
        if not agreement_info["full_agreement"]:
            max_conf = min(max_conf, 0.85)
        
        # Reduce max confidence for short audio
        if audio_duration < 3.0:
            duration_factor = audio_duration / 3.0
            max_conf = min(max_conf, 0.7 + 0.15 * duration_factor)
        
        # Reduce max confidence if feature extraction had issues
        if features.partial_extraction:
            max_conf = min(max_conf, 0.8)
        
        if len(features.failed_features) > 2:
            max_conf = min(max_conf, 0.7)
        
        # Apply bounds
        bounded_confidence = max(min_conf, min(confidence, max_conf))
        
        logger.debug(
            "Applied confidence bounds",
            original=confidence,
            bounded=bounded_confidence,
            max_allowed=max_conf
        )
        
        return round(bounded_confidence, 3)
    
    def _generate_explanation(
        self,
        classification: Classification,
        confidence: float,
        tier_results: List[DetectionResult],
        agreement_info: Dict,
        audio_duration: float
    ) -> Tuple[str, List[str]]:
        """Generate human-readable forensic explanation."""
        decision_factors = []
        
        # Collect all artifacts from all tiers
        all_artifacts = []
        for result in tier_results:
            all_artifacts.extend(result.artifacts)
        
        # Generate artifact descriptions
        artifact_descriptions = self._describe_artifacts(all_artifacts, classification)
        
        # Determine explanation template
        template_key = self._select_template(classification, confidence, agreement_info)
        
        # Build limitation reasons if needed
        limitation_reason = self._get_limitation_reason(
            audio_duration,
            agreement_info,
            tier_results
        )
        
        # Build conservative note
        conservative_note = ""
        if not agreement_info["full_agreement"]:
            conservative_note = "Note: Detection methods showed some disagreement; confidence has been adjusted conservatively."
            decision_factors.append("Tier disagreement detected")
        
        if audio_duration < 3.0:
            conservative_note += f" Analysis was limited by short audio duration ({audio_duration:.1f}s)."
            decision_factors.append(f"Short audio duration ({audio_duration:.1f}s)")
        
        # Format explanation
        explanation = EXPLANATION_TEMPLATES[template_key].format(
            artifacts=artifact_descriptions if artifact_descriptions else "no specific artifacts",
            limitation_reason=limitation_reason,
            conservative_note=conservative_note.strip()
        )
        
        # Add key decision factors
        if classification == Classification.AI_GENERATED:
            ai_artifacts = [a for a in all_artifacts if a.indicates == Classification.AI_GENERATED]
            for artifact in ai_artifacts[:3]:  # Top 3 most significant
                decision_factors.append(f"AI signal: {artifact.name}")
        else:
            human_artifacts = [a for a in all_artifacts if a.indicates == Classification.HUMAN]
            for artifact in human_artifacts[:3]:
                decision_factors.append(f"Human signal: {artifact.name}")
        
        return explanation.strip(), decision_factors
    
    def _describe_artifacts(
        self, 
        artifacts: List[FeatureArtifact],
        overall_classification: Classification
    ) -> str:
        """Convert artifacts to human-readable descriptions."""
        # Sort by significance and relevance to classification
        relevant_artifacts = [
            a for a in artifacts 
            if a.indicates == overall_classification or a.significance == "High"
        ]
        
        # Limit to top 4 most significant
        high_sig = [a for a in relevant_artifacts if a.significance == "High"][:2]
        med_sig = [a for a in relevant_artifacts if a.significance == "Medium"][:2]
        selected = high_sig + med_sig
        
        if not selected:
            selected = artifacts[:3]
        
        descriptions = []
        for artifact in selected:
            template_dict = ARTIFACT_DESCRIPTIONS.get(artifact.name, {})
            template = template_dict.get(
                artifact.indicates,
                f"{artifact.name}={artifact.value:.4f}"
            )
            
            try:
                desc = template.format(value=artifact.value, threshold=artifact.threshold)
            except:
                desc = f"{artifact.name}={artifact.value:.4f}"
            
            descriptions.append(desc)
        
        return "; ".join(descriptions)
    
    def _select_template(
        self,
        classification: Classification,
        confidence: float,
        agreement_info: Dict
    ) -> str:
        """Select appropriate explanation template."""
        if agreement_info["has_conflict"] and confidence < 0.55:
            return "uncertain"
        
        if classification == Classification.AI_GENERATED:
            if confidence >= 0.75:
                return "strong_ai"
            elif confidence >= 0.55:
                return "moderate_ai"
            else:
                return "weak_ai"
        else:
            if confidence >= 0.75:
                return "strong_human"
            elif confidence >= 0.55:
                return "moderate_human"
            else:
                return "weak_human"
    
    def _get_limitation_reason(
        self,
        audio_duration: float,
        agreement_info: Dict,
        tier_results: List[DetectionResult]
    ) -> str:
        """Generate reason for limited confidence."""
        reasons = []
        
        if audio_duration < 2.0:
            reasons.append("very short audio sample")
        elif audio_duration < 3.0:
            reasons.append("limited audio duration")
        
        if agreement_info["has_conflict"]:
            reasons.append("conflicting detection signals")
        
        inactive_tiers = [r.tier_name for r in tier_results if not r.active]
        if inactive_tiers:
            reasons.append(f"unavailable detection methods ({', '.join(inactive_tiers)})")
        
        return ", ".join(reasons) if reasons else "edge case characteristics"
    
    def _create_tier_summaries(self, results: List[DetectionResult]) -> List[TierResult]:
        """Create TierResult summaries for response."""
        return [
            TierResult(
                tier_name=r.tier_name,
                classification=r.classification,
                confidence=round(r.confidence, 3),
                artifacts=r.artifacts,
                active=r.active
            )
            for r in results
        ]
    
    def _create_fallback_result(self, tier_results: List[DetectionResult]) -> FusionResult:
        """Create fallback result when no tiers are active."""
        return FusionResult(
            classification=Classification.HUMAN,
            confidence=0.5,
            explanation=(
                "Unable to perform reliable analysis. "
                "All detection methods are unavailable or failed. "
                "Returning default classification with minimum confidence. "
                "Result should not be used for decision-making."
            ),
            tier_results=self._create_tier_summaries(tier_results),
            decision_factors=["All detection tiers unavailable"],
            is_conservative=True
        )


# Singleton instance
fusion_engine = FusionEngine()
