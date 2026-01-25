"""
Example Requests and Tests
==========================
Demonstrates how to use the Voice Detection API.
"""

import base64
import httpx
import json
from pathlib import Path


# Configuration
API_URL = "http://localhost:8000"
API_KEY = "demo-key-12345"


def encode_audio_file(file_path: str) -> str:
    """Encode an audio file to base64."""
    with open(file_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def detect_voice(audio_base64: str, detailed: bool = False) -> dict:
    """
    Call the voice detection API.
    
    Args:
        audio_base64: Base64-encoded MP3 audio
        detailed: Whether to get detailed response
        
    Returns:
        API response as dictionary
    """
    endpoint = "/detect-voice/detailed" if detailed else "/detect-voice"
    
    response = httpx.post(
        f"{API_URL}{endpoint}",
        json={"audio_base64": audio_base64},
        headers={"X-API-Key": API_KEY},
        timeout=60.0
    )
    
    return response.json()


def health_check() -> dict:
    """Check API health."""
    response = httpx.get(f"{API_URL}/health")
    return response.json()


# Example usage
if __name__ == "__main__":
    print("=" * 60)
    print("Voice Detection API - Example Client")
    print("=" * 60)
    
    # 1. Health check
    print("\n1. Health Check")
    print("-" * 40)
    try:
        health = health_check()
        print(json.dumps(health, indent=2))
    except Exception as e:
        print(f"Health check failed: {e}")
        print("Make sure the API is running on http://localhost:8000")
    
    # 2. Example with file (if available)
    print("\n2. Voice Detection")
    print("-" * 40)
    
    # Check for sample audio file
    sample_files = list(Path(".").glob("*.mp3")) + list(Path("samples").glob("*.mp3"))
    
    if sample_files:
        sample_file = sample_files[0]
        print(f"Using sample file: {sample_file}")
        
        try:
            audio_base64 = encode_audio_file(str(sample_file))
            result = detect_voice(audio_base64, detailed=True)
            
            print("\nResult:")
            print(json.dumps(result, indent=2))
            
        except Exception as e:
            print(f"Detection failed: {e}")
    else:
        print("No sample MP3 files found.")
        print("\nTo test the API, you can use curl:")
        print("""
# Encode your audio file
base64 your_audio.mp3 > audio_base64.txt

# Call the API
curl -X POST http://localhost:8000/detect-voice \\
  -H "Content-Type: application/json" \\
  -H "X-API-Key: demo-key-12345" \\
  -d '{"audio_base64": "<paste base64 content here>"}'
        """)
    
    # 3. Example request/response format
    print("\n3. Example Request/Response Format")
    print("-" * 40)
    
    example_request = {
        "audio_base64": "SUQzBAAAAAAAI1RTU0UAAAAPAAADTGF2ZjU4Ljc2LjEwMAAAAAAAAAAA..."
    }
    
    example_response_human = {
        "classification": "HUMAN",
        "confidence": 0.82,
        "explanation": "Analysis indicates natural human speech. The audio exhibits typical human voice characteristics: natural pitch variations detected (jitter=0.0234); normal amplitude fluctuations present (shimmer=0.0456); natural pause rhythm detected (entropy=2.34). Natural micro-variations in pitch and amplitude are present."
    }
    
    example_response_ai = {
        "classification": "AI_GENERATED",
        "confidence": 0.78,
        "explanation": "Analysis suggests AI-generated speech with moderate confidence. Detected artifacts: pitch is unnaturally stable (jitter=0.0089, below human norm of 0.0150); pause patterns are unnaturally regular (entropy=1.23, below 1.80); amplitude variation is too consistent (shimmer=0.0234, below 0.0350). Some indicators are consistent with synthetic voice generation. Note: Detection methods showed some disagreement; confidence has been adjusted conservatively."
    }
    
    print("Request format:")
    print(json.dumps(example_request, indent=2))
    
    print("\nResponse (Human detected):")
    print(json.dumps(example_response_human, indent=2))
    
    print("\nResponse (AI detected):")
    print(json.dumps(example_response_ai, indent=2))
