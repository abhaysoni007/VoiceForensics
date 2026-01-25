# AI-Generated Voice Detection API

<div align="center">

![Version](https://img.shields.io/badge/version-1.0.0-blue)
![Python](https://img.shields.io/badge/python-3.11+-green)
![License](https://img.shields.io/badge/license-MIT-yellow)
![Docker](https://img.shields.io/badge/docker-ready-blue)

**A robust, explainable, and ethically-designed voice forensics API for detecting AI-generated speech**

</div>

---

## 🎯 Overview

This API provides state-of-the-art detection of AI-generated voices using a multi-tiered approach that combines:

- **Rule-based Forensic Heuristics** - Acoustic science-based detection
- **Statistical Anomaly Detection** - Distribution analysis without training data
- **Neural Network Analysis** - CNN + BiLSTM architecture (mock weights for hackathon)

The system is designed to work **without training data** while still providing reliable, explainable results.

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| 🌐 **Language Agnostic** | Works with Tamil, English, Hindi, Malayalam, Telugu, and more |
| 🔬 **Explainable AI** | Every decision comes with forensic-level explanations |
| 🛡️ **Conservative Approach** | Prefers accuracy over confidence with graceful degradation |
| ⚡ **Async Processing** | Non-blocking request handling for high throughput |
| 🐳 **Docker Ready** | One-command deployment with Docker Compose |
| 🔒 **Secure** | API key authentication with rate limiting |

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Voice Detection API                       │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────┐  │
│  │   Base64     │───▶│    Audio     │───▶│     Feature      │  │
│  │   Decode     │    │ Preprocessing │    │   Extraction     │  │
│  └──────────────┘    └──────────────┘    └──────────────────┘  │
│                                                   │              │
│                                                   ▼              │
│  ┌─────────────────────────────────────────────────────────────┐│
│  │                    Detection Tiers                          ││
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐ ││
│  │  │   Tier 1    │  │   Tier 2    │  │       Tier 3        │ ││
│  │  │  Forensic   │  │ Statistical │  │   Neural Network    │ ││
│  │  │ Heuristics  │  │  Anomaly    │  │   (Mock Mode)       │ ││
│  │  └─────────────┘  └─────────────┘  └─────────────────────┘ ││
│  └─────────────────────────────────────────────────────────────┘│
│                                │                                 │
│                                ▼                                 │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              Decision Fusion Engine                       │   │
│  │  • Conservative confidence calibration                    │   │
│  │  • Conflict resolution with penalties                     │   │
│  │  • Explainability generation                              │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                │                                 │
│                                ▼                                 │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │                    JSON Response                          │   │
│  │  { classification, confidence, explanation }              │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

## 🚀 Quick Start

### Using Docker (Recommended)

```bash
# Clone and start
git clone <repository>
cd voice-detection-api

# Start the API
docker-compose up -d

# Check health
curl http://localhost:8000/health
```

### Local Development

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # or `venv\Scripts\activate` on Windows

# Install dependencies
pip install -r requirements.txt

# Run the API
uvicorn app.main:app --reload --port 8000
```

## 📡 API Endpoints

### Health Check
```http
GET /health
```

No authentication required. Returns API status and available detection tiers.

### Voice Detection
```http
POST /detect-voice
Content-Type: application/json
X-API-Key: your-api-key

{
  "audio_base64": "<base64-encoded-mp3>"
}
```

**Response:**
```json
{
  "classification": "AI_GENERATED",
  "confidence": 0.78,
  "explanation": "Analysis suggests AI-generated speech with moderate confidence. Detected artifacts: pitch is unnaturally stable (jitter=0.0089, below human norm of 0.0150); pause patterns are unnaturally regular (entropy=1.23). Note: Detection methods showed some disagreement; confidence has been adjusted conservatively."
}
```

### Detailed Detection
```http
POST /detect-voice/detailed
```

Same as above but includes full forensic breakdown with tier results.

## 🔐 Authentication

All endpoints except `/health` require an API key:

```bash
curl -X POST http://localhost:8000/detect-voice \
  -H "Content-Type: application/json" \
  -H "X-API-Key: demo-key-12345" \
  -d '{"audio_base64": "..."}'
```

Default API keys (change in production!):
- `demo-key-12345`
- `hackathon-eval-key`

## 🔬 Detection Features

### Extracted Audio Features

| Category | Features |
|----------|----------|
| **Spectral** | Mel spectrogram, spectral flatness, centroid, bandwidth, rolloff |
| **CQCC** | Constant-Q cepstral coefficients (effective for synthetic speech) |
| **Pitch** | F0 mean/std, jitter, shimmer, harmonics-to-noise ratio |
| **Temporal** | Zero-crossing rate, pause durations, pause entropy, speech rate |
| **Phase** | Phase coherence, phase variance |
| **Statistical** | Kurtosis, skewness |

### AI Voice Detection Signals

| Signal | Human Characteristic | AI Characteristic |
|--------|---------------------|-------------------|
| Pitch Jitter | 0.5-1.5% variation | < 0.5% (too stable) |
| Shimmer | Natural variation | Too consistent |
| Pause Entropy | High (irregular) | Low (mechanical regularity) |
| Phase Coherence | Natural variation | Unnaturally high |
| Spectral Flatness | Variable | Often too uniform |

## 🛡️ Fallback Behavior & Graceful Degradation

The system is designed to **always return a result**, even when components fail:

### Tier Fallback Strategy

1. **Tier 3 (Neural Network) fails** → Tiers 1 & 2 continue, confidence capped at 85%
2. **Tier 2 (Statistical) fails** → Tiers 1 & 3 continue, confidence capped at 80%
3. **Tier 1 (Forensic) fails** → System degrades significantly, confidence capped at 70%
4. **All tiers fail** → Returns `HUMAN` with 50% confidence and warning explanation

### Feature Extraction Fallback

- Individual feature groups can fail independently
- System tracks which features failed and adjusts confidence
- Partial extraction still produces usable results

### Confidence Calibration

The system applies **conservative confidence bounds**:

```
Minimum confidence: 15% (never returns < 0.15)
Maximum confidence: 92% (never returns > 0.92)

Penalties applied for:
- Tier disagreement: -15% per disagreement
- Short audio (< 3s): scaled reduction
- Partial feature extraction: -10%
- Multiple failed features: -20%
```

## ⚖️ Ethical Considerations

### Design Principles

1. **Transparency**: Every detection includes a human-readable explanation
2. **Uncertainty**: System clearly indicates when it's uncertain
3. **No False Certainty**: Confidence is capped to prevent over-reliance
4. **Graceful Failure**: Errors result in cautious defaults, not crashes

### Limitations (Honest Disclosure)

- Mock neural network weights (real training data would improve accuracy)
- Short audio samples (< 3s) have reduced reliability
- Adversarial audio could potentially evade detection
- Novel TTS systems may not match known patterns

### Recommended Use

✅ **Appropriate uses:**
- Content moderation assistance (with human review)
- Research and analysis
- Flagging content for manual review
- Educational purposes

❌ **Not recommended for:**
- Sole basis for legal decisions
- Automated punishment systems
- High-stakes decisions without human oversight

## 🧪 Testing

```bash
# Run tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=app --cov-report=html
```

## 📁 Project Structure

```
voice-detection-api/
├── app/
│   ├── __init__.py
│   ├── main.py           # FastAPI application
│   ├── config.py         # Configuration management
│   ├── schemas.py        # Pydantic models
│   ├── auth.py           # Authentication middleware
│   ├── preprocessing.py  # Audio preprocessing
│   ├── features.py       # Feature extraction
│   ├── detection.py      # Detection tiers
│   └── fusion.py         # Decision fusion & explainability
├── tests/
│   └── test_api.py       # Test suite
├── examples/
│   └── client_example.py # Example client code
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## 🔧 Configuration

Environment variables (see `.env.example`):

```env
DEBUG=false
LOG_LEVEL=INFO
API_KEYS=your-key-1,your-key-2
API_KEY_HEADER=X-API-Key
```

## 📊 Performance

| Metric | Value |
|--------|-------|
| Average latency | < 500ms for 10s audio |
| Max audio duration | 5 minutes |
| Rate limit | 60 requests/minute |
| Max file size | 25 MB |

## 🤝 Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

## 📄 License

MIT License - See LICENSE file for details.

---

<div align="center">

**Built for ethical AI evaluation** 🎯

*Hackathon-ready • Production-designed • Explainable by default*

</div>
#   V o i c e F o r e n s i c s  
 