"""
AI-Generated Voice Detection API
=================================
Main FastAPI application with all endpoints and error handling.
"""

import time
import asyncio
from contextlib import asynccontextmanager
from typing import Optional
import structlog
from fastapi import FastAPI, Depends, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.openapi.utils import get_openapi

from app.config import settings
from app.schemas import (
    VoiceDetectionRequest,
    VoiceDetectionResponse,
    ErrorResponse,
    HealthResponse
)
from app.auth import (
    verify_api_key,
    AuthMiddleware,
    RequestSizeLimitMiddleware
)
from app.preprocessing import audio_preprocessor, AudioProcessingError
from app.features import feature_extractor
from app.detection import detection_engine
from app.fusion import fusion_engine

# Configure structured logging
structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.JSONRenderer()
    ],
    wrapper_class=structlog.stdlib.BoundLogger,
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
)

logger = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    logger.info(
        "Starting Voice Forensics API",
        version=settings.app_version,
        debug=settings.debug
    )
    
    # Startup: verify components are ready
    available_tiers = detection_engine.get_available_tiers()
    logger.info("Detection tiers available", tiers=available_tiers)
    
    yield
    
    # Shutdown
    logger.info("Shutting down Voice Forensics API")


# Create FastAPI app
app = FastAPI(
    title=settings.app_name,
    description="""
## AI-Generated Voice Detection API

A robust, explainable, and ethically-designed voice forensics system for detecting 
AI-generated speech in audio samples.

### Features

- **Multi-tier Detection**: Combines rule-based forensics, statistical analysis, and neural networks
- **Language Agnostic**: Works with Tamil, English, Hindi, Malayalam, Telugu, and more
- **Explainable Results**: Every decision comes with forensic-level explanations
- **Conservative Approach**: Prefers accuracy over confidence, with graceful degradation

### Authentication

All endpoints except `/health` require an API key in the `X-API-Key` header.

### Input Format

Audio must be provided as **base64-encoded MP3** data.
    """,
    version=settings.app_version,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(RequestSizeLimitMiddleware, max_size_mb=settings.api.max_request_size_mb)
app.add_middleware(AuthMiddleware, exclude_paths=["/health", "/docs", "/redoc", "/openapi.json", "/"])


# Exception handlers
@app.exception_handler(AudioProcessingError)
async def audio_processing_exception_handler(request: Request, exc: AudioProcessingError):
    """Handle audio processing errors."""
    logger.error("Audio processing error", error_code=exc.error_code, message=exc.message)
    return JSONResponse(
        status_code=400,
        content={
            "error": exc.error_code,
            "message": exc.message,
            "details": None
        }
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Handle HTTP exceptions."""
    if isinstance(exc.detail, dict):
        return JSONResponse(status_code=exc.status_code, content=exc.detail)
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": "HTTP_ERROR", "message": str(exc.detail), "details": None}
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle unexpected exceptions."""
    logger.exception("Unexpected error", error=str(exc))
    return JSONResponse(
        status_code=500,
        content={
            "error": "INTERNAL_ERROR",
            "message": "An unexpected error occurred. Please try again.",
            "details": {"type": type(exc).__name__} if settings.debug else None
        }
    )


# Endpoints
@app.get("/", include_in_schema=False)
async def root():
    """Root endpoint redirect to docs."""
    return {"message": "Voice Forensics API", "docs": "/docs"}


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="Health Check"
)
async def health_check():
    """
    Check API health and available detection tiers.
    
    This endpoint does not require authentication.
    """
    return HealthResponse(
        status="healthy",
        version=settings.app_version,
        tiers_available=detection_engine.get_available_tiers()
    )


@app.post(
    "/detect-voice",
    response_model=VoiceDetectionResponse,
    responses={
        200: {"model": VoiceDetectionResponse, "description": "Successful detection"},
        400: {"model": ErrorResponse, "description": "Invalid audio or request"},
        401: {"model": ErrorResponse, "description": "Unauthorized"},
        429: {"model": ErrorResponse, "description": "Rate limit exceeded"},
        500: {"model": ErrorResponse, "description": "Internal server error"}
    },
    tags=["Detection"],
    summary="Detect AI-Generated Voice"
)
async def detect_voice(
    request: VoiceDetectionRequest,
    api_key: str = Depends(verify_api_key)
) -> VoiceDetectionResponse:
    """
    Analyze audio to determine if it contains AI-generated or human speech.
    
    ## Input
    
    - **classification**: Either `AI_GENERATED` or `HUMAN`
    - **confidence**: Confidence score from 0.0 to 1.0
    
    ## Processing
    
    The audio goes through:
    1. Preprocessing (format conversion, normalization)
    2. Feature extraction (spectral, temporal, prosodic features)
    3. Multi-tier detection (forensic rules, statistics, neural network)
    4. Decision fusion with explainability
    
    ## Languages Supported
    
    Language-agnostic analysis works with Tamil, English, Hindi, Malayalam, Telugu, and more.
    """
    start_time = time.time()
    
    logger.info("Starting voice detection")
    
    # Use asyncio timeout to prevent hanging (25 second timeout)
    try:
        async with asyncio.timeout(25):
            # Run processing in thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            
            # Step 1: Preprocess audio
            processed_audio = await loop.run_in_executor(
                None,
                audio_preprocessor.process,
                request.audio_base64
            )
            
            logger.info(
                "Audio preprocessed",
                duration=processed_audio.duration_seconds,
                sample_rate=processed_audio.sample_rate
            )
            
            # Step 2: Extract features
            features = await loop.run_in_executor(
                None,
                feature_extractor.extract,
                processed_audio
            )
            
            # Free processed audio memory after feature extraction
            del processed_audio.waveform
            
            logger.info(
                "Features extracted",
                success=features.extraction_success,
                failed_features=features.failed_features
            )
            
            # Step 3: Run detection tiers
            tier_results = await loop.run_in_executor(
                None,
                detection_engine.run_all_tiers,
                features
            )
            
            # Step 4: Fuse results
            fusion_result = await loop.run_in_executor(
                None,
                fusion_engine.fuse,
                tier_results,
                features,
                5.0  # Use fixed duration since waveform is freed
            )
            
            processing_time = (time.time() - start_time) * 1000
            
            logger.info(
                "Detection complete",
                classification=fusion_result.classification.value,
                confidence=fusion_result.confidence,
                processing_time_ms=round(processing_time, 2)
            )
            
            return VoiceDetectionResponse(
                classification=fusion_result.classification,
                confidence=float(fusion_result.confidence)  # Ensure plain Python float
            )
    
    except asyncio.TimeoutError:
        processing_time = (time.time() - start_time) * 1000
        logger.error("Request timed out", processing_time_ms=round(processing_time, 2))
        raise HTTPException(
            status_code=504,
            detail={
                "error": "REQUEST_TIMEOUT",
                "message": "Audio processing took too long. Try with a shorter audio clip.",
                "details": None
            }
        )


# Custom OpenAPI schema
def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema
    
    openapi_schema = get_openapi(
        title=settings.app_name,
        version=settings.app_version,
        description=app.description,
        routes=app.routes,
    )
    
    # Add security scheme
    openapi_schema["components"]["securitySchemes"] = {
        "ApiKeyAuth": {
            "type": "apiKey",
            "in": "header",
            "name": settings.api.api_key_header
        }
    }
    
    # Apply security to all endpoints except health
    for path in openapi_schema["paths"]:
        if path != "/health":
            for method in openapi_schema["paths"][path]:
                openapi_schema["paths"][path][method]["security"] = [{"ApiKeyAuth": []}]
    
    app.openapi_schema = openapi_schema
    return app.openapi_schema


app.openapi = custom_openapi


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.debug,
        log_level=settings.log_level.lower()
    )
