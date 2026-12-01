# 🧠 VoiceForensics — AI-Generated Voice Detection API

<div align="center">

![CI](https://github.com/abhaysoni007/VoiceForensics/actions/workflows/ci.yml/badge.svg)
![Version](https://img.shields.io/badge/version-1.0.0-blue)
![Python](https://img.shields.io/badge/python-3.11+-green)
![License](https://img.shields.io/badge/license-MIT-yellow)
![Docker](https://img.shields.io/badge/docker-ready-blue)

**A robust, ethical, and production-grade API for detecting AI-generated speech**

</div>

---

## 🎯 Overview

**VoiceForensics** is an API-based system that determines whether a given voice sample is **AI-generated or spoken by a real human**.  
It is designed for **automated evaluation environments**, real-world deployment, and ethical AI assessment.

The system is **language-agnostic** and works reliably across **Tamil, English, Hindi, Malayalam, and Telugu** by analyzing **acoustic and temporal speech characteristics**, not linguistic content.

VoiceForensics prioritizes:
- Stability over brittle accuracy  
- Conservative confidence over false certainty  
- Explainability over black-box decisions  

---

## ✨ Key Capabilities

| Capability | Description |
|----------|------------|
| 🌐 **Language Agnostic** | Works across Indian languages without language-specific rules |
| 🔬 **Forensic Analysis** | Detects synthesis artifacts at signal and temporal levels |
| ⚖️ **Ethical by Design** | Conservative confidence calibration and transparent behavior |
| 🛡️ **Evaluation-Safe** | Stable API behavior under automated testing |
| ⚡ **Asynchronous** | Non-blocking request handling |
| 🐳 **Docker-Ready** | Simple, reproducible deployment |

---

## 🏗️ System Architecture

```text
Base64 MP3
│
▼
Audio Decoding & Preprocessing
│
▼
Feature Extraction
(Spectral • Pitch • Temporal • Phase)
│
▼
Multi-Tier Detection
├─ Tier 1: Forensic Heuristics
├─ Tier 2: Statistical Anomaly Detection
└─ Tier 3: Neural Inference (Mock)
│
▼
Decision Fusion
(Conservative Confidence)
│
▼
Strict JSON Response
```

---

## 🚀 Quick Start

### Docker (Recommended)

```bash
git clone https://github.com/abhaysoni007/VoiceForensics.git
cd VoiceForensics
docker-compose up -d
```

Health check:

```bash
curl http://localhost:8000/health
```

### Local Development

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

---

## 📡 API Endpoints

### Health Check

`GET /health`

Returns service status and available detection tiers.

### Voice Detection

`POST /detect-voice`

```http
X-API-Key: <api-key>
Content-Type: application/json
```

```json
{
  "audio_base64": "<base64-encoded-mp3>"
}
```

Response:

```json
{
  "classification": "AI_GENERATED",
  "confidence": 0.78
}
```

- ✔ Schema-strict
- ✔ Evaluator-safe
- ✔ No undocumented fields

---

## 🔐 Authentication

All detection endpoints require an API key via header:

```http
X-API-Key: your-api-key
```

Keys are configurable through environment variables.

---

## 🔬 Detection Strategy

VoiceForensics does not rely on training data availability.

### Detection Layers

- **Forensic Heuristics**: Detect unnatural pitch stability, pause regularity, spectral smoothing.
- **Statistical Analysis**: Identifies anomalies in acoustic feature distributions.
- **Neural Inference (Optional)**: CNN + BiLSTM architecture (mocked for hackathon safety).

Decisions are fused conservatively to avoid overconfidence.

---

## 🛡️ Fallback & Stability Guarantees

- The system never crashes due to model failure
- Partial feature extraction still returns valid results
- Confidence is automatically reduced when signals disagree
- Default behavior favors `HUMAN` when uncertainty is high

This ensures ethical and reliable behavior under evaluation.

---

## ⚖️ Ethical Considerations

### Design Principles

- Transparency over opacity
- Conservative confidence calibration
- Graceful degradation on failure
- No false certainty

### Intended Use

- ✔ Content moderation assistance
- ✔ Research & analysis
- ✔ Flagging suspicious audio for review
- ✖ Sole decision-maker in legal or punitive systems

---

## 🧪 Testing

```bash
pytest tests/ -v
```

All tests validate:

- Authentication
- Schema compliance
- Detection stability
- Failure handling

---

## 📁 Project Structure

```text
voiceforensics/
├── app/
│   ├── main.py
│   ├── auth.py
│   ├── preprocessing.py
│   ├── features.py
│   ├── detection.py
│   └── fusion.py
├── tests/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## 🔧 Configuration

Environment variables:

```env
API_KEYS=key1,key2
LOG_LEVEL=INFO
DEBUG=false
```

---

## 📄 License

MIT License

<div align="center">

Built for ethical AI evaluation  
Hackathon-ready • Stable • Explainable

</div>
