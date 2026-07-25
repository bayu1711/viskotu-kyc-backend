# Viskotu KYC Micro-API

> A stateless, production-ready **Model-as-a-Service** micro-API built with **FastAPI**, **DeepFace**, and **PaddleOCR**.  
> Zero disk writes. Zero PII storage. Everything happens in-memory.

---

## Architecture at a Glance

```
viskotu-kyc-backend/
├── main.py                 # FastAPI app, middleware, CORS, lifespan, /health
├── config.py               # Pydantic V2 BaseSettings (all env-var config)
├── schemas.py              # Pydantic V2 request/response models
├── services/
│   ├── image_utils.py      # In-memory Base64/URL → OpenCV BGR array
│   ├── ocr_service.py      # PaddleOCR singleton wrapper
│   └── face_service.py     # DeepFace verification, analysis, embeddings
├── routers/
│   ├── verify.py           # POST /api/v1/face/verify
│   ├── ocr.py              # POST /api/v1/document/ocr
│   └── analyze.py          # POST /api/v1/face/analyze
├── Dockerfile              # Multi-stage CPU-optimised build
├── requirements.txt        # Pinned dependencies
└── .env.example            # Environment variable template
```

---

## Quickstart — Local Development

### 1. Prerequisites
- Python 3.11+
- (Optional) `virtualenv` or `conda`

### 2. Clone & Install

```bash
git clone https://github.com/your-org/viskotu-kyc-backend.git
cd viskotu-kyc-backend

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure Environment

```bash
cp .env.example .env
# Edit .env and set your VALID_API_KEYS
```

### 4. Run the Server

```bash
python main.py
# or with uvicorn directly:
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Server starts at **http://localhost:8000**  
Interactive docs: **http://localhost:8000/docs**

---

## Docker

### Build
```bash
docker build -t viskotu-kyc-api:latest .
```

### Run
```bash
docker run -d \
  -p 8000:8000 \
  -e VALID_API_KEYS="your-production-key" \
  -e DEBUG=false \
  --name kyc-api \
  viskotu-kyc-api:latest
```

### Docker Compose (with optional Nginx reverse proxy)
```yaml
version: "3.9"
services:
  kyc-api:
    image: viskotu-kyc-api:latest
    ports:
      - "8000:8000"
    environment:
      VALID_API_KEYS: "your-key-here"
      OCR_LANG: en
      DEFAULT_FACE_MODEL: ArcFace
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 90s
```

---

## API Reference

All endpoints (except `/health`) require the `X-API-Key` header.

### Authentication

```
X-API-Key: your-api-key-here
```

---

### GET /health

Check service readiness and memory footprint.

```bash
curl http://localhost:8000/health
```

**Response**
```json
{
  "status": "ok",
  "version": "1.0.0",
  "memory_rss_mb": 842.5,
  "memory_vms_mb": 3120.1,
  "models_loaded": {
    "ArcFace": true,
    "FaceNet": true,
    "PaddleOCR": true
  }
}
```

---

### POST /api/v1/face/verify

Compare two face images. Use for **ID vs Selfie** or **Selfie vs Selfie** matching.

**Request Body**
```json
{
  "img1_base64": "<base64-encoded-image>",
  "img2_base64": "<base64-encoded-image>",
  "model_name": "ArcFace",
  "detector_backend": "retinaface",
  "distance_metric": "cosine"
}
```

> You can also use `img1_url` / `img2_url` instead of base64.

**cURL Example**
```bash
IMG1=$(base64 -i id_photo.jpg)
IMG2=$(base64 -i selfie.jpg)

curl -s -X POST http://localhost:8000/api/v1/face/verify \
  -H "X-API-Key: dev-key-change-me" \
  -H "Content-Type: application/json" \
  -d "{
    \"img1_base64\": \"$IMG1\",
    \"img2_base64\": \"$IMG2\",
    \"model_name\": \"ArcFace\"
  }" | jq
```

**Response**
```json
{
  "match": true,
  "distance": 0.21453,
  "threshold": 0.68,
  "similarity_confidence": 0.7854,
  "model_used": "ArcFace",
  "detector_used": "retinaface",
  "distance_metric": "cosine"
}
```

---

### POST /api/v1/document/ocr

Extract all text from a document image (ID card, passport, invoice…).

**Request Body**
```json
{
  "image_base64": "<base64-encoded-image>",
  "language": "en"
}
```

**cURL Example**
```bash
IMG=$(base64 -i document.jpg)

curl -s -X POST http://localhost:8000/api/v1/document/ocr \
  -H "X-API-Key: dev-key-change-me" \
  -H "Content-Type: application/json" \
  -d "{\"image_base64\": \"$IMG\"}" | jq
```

**Response**
```json
{
  "text_blocks": [
    {
      "text": "JOHN SMITH",
      "confidence": 0.9987,
      "bounding_box": [[42.0, 18.0], [198.0, 18.0], [198.0, 46.0], [42.0, 46.0]]
    },
    {
      "text": "DOB: 1990-05-14",
      "confidence": 0.9741,
      "bounding_box": [[42.0, 58.0], [210.0, 58.0], [210.0, 84.0], [42.0, 84.0]]
    }
  ],
  "full_text": "JOHN SMITH\nDOB: 1990-05-14",
  "average_confidence": 0.9864,
  "total_blocks": 2
}
```

---

### POST /api/v1/face/analyze

Detect age, gender, race, and emotion for all faces in an image.

**Request Body**
```json
{
  "image_base64": "<base64-encoded-image>",
  "actions": ["age", "gender", "emotion"],
  "detector_backend": "retinaface"
}
```

**cURL Example**
```bash
IMG=$(base64 -i portrait.jpg)

curl -s -X POST http://localhost:8000/api/v1/face/analyze \
  -H "X-API-Key: dev-key-change-me" \
  -H "Content-Type: application/json" \
  -d "{
    \"image_base64\": \"$IMG\",
    \"actions\": [\"age\", \"gender\", \"emotion\"]
  }" | jq
```

**Response**
```json
{
  "faces_detected": 1,
  "results": [
    {
      "face_index": 0,
      "face_region": { "x": 120, "y": 48, "w": 200, "h": 220 },
      "age": 28.0,
      "gender": {
        "dominant_gender": "Man",
        "scores": { "Man": 0.9834, "Woman": 0.0166 }
      },
      "race": null,
      "emotion": {
        "dominant_emotion": "neutral",
        "scores": {
          "angry": 0.0021,
          "disgust": 0.0002,
          "fear": 0.0008,
          "happy": 0.1254,
          "sad": 0.0156,
          "surprise": 0.0043,
          "neutral": 0.8516
        }
      }
    }
  ],
  "actions_performed": ["age", "gender", "emotion"]
}
```

---

## Configuration Reference

All settings are read from environment variables (or a `.env` file).

| Variable | Default | Description |
|---|---|---|
| `APP_NAME` | `Viskotu KYC Micro-API` | Service display name |
| `APP_VERSION` | `1.0.0` | API version string |
| `DEBUG` | `false` | Enable debug logging & hot-reload |
| `HOST` | `0.0.0.0` | Bind address |
| `PORT` | `8000` | Listen port |
| `VALID_API_KEYS` | `dev-key-change-me` | Comma-separated valid API keys |
| `CORS_ORIGINS` | `*` | Comma-separated allowed CORS origins |
| `DEFAULT_FACE_MODEL` | `ArcFace` | DeepFace recognition model |
| `DEFAULT_DETECTOR_BACKEND` | `retinaface` | Face detection backend |
| `FACE_DISTANCE_METRIC` | `cosine` | Embedding distance metric |
| `ENFORCE_FACE_DETECTION` | `false` | Raise error if no face detected |
| `OCR_LANG` | `en` | PaddleOCR language pack |
| `OCR_USE_ANGLE_CLS` | `true` | Enable text-angle classification |
| `OCR_USE_GPU` | `false` | Use GPU for PaddleOCR |
| `MAX_IMAGE_BYTES` | `10485760` | Max image size (10 MB) |
| `URL_FETCH_TIMEOUT_SECONDS` | `10` | Timeout for URL image fetching |

---

## Supported Models

### Face Recognition (DeepFace)
| Model | Accuracy | Speed | Notes |
|---|---|---|---|
| `ArcFace` | ⭐⭐⭐⭐⭐ | Medium | **Recommended** for KYC |
| `Facenet512` | ⭐⭐⭐⭐⭐ | Medium | High accuracy variant |
| `FaceNet` | ⭐⭐⭐⭐ | Fast | Good balance |
| `VGG-Face` | ⭐⭐⭐ | Slow | Older, larger model |

### Face Detectors
| Backend | Accuracy | Speed |
|---|---|---|
| `retinaface` | ⭐⭐⭐⭐⭐ | Medium — **Recommended** |
| `mtcnn` | ⭐⭐⭐⭐ | Medium |
| `opencv` | ⭐⭐ | Fast |
| `mediapipe` | ⭐⭐⭐ | Very Fast |

---

## Statelessness & Security Notes

- **No database**: Zero database connections or external storage.
- **No disk writes**: All image data lives in `io.BytesIO` buffers and numpy arrays only.
- **Memory management**: Every endpoint calls `gc.collect()` in a `finally` block.
- **API Key gate**: `X-API-Key` middleware is ready to be plugged into Kong / AWS API Gateway / Unkey for rate limiting and per-key billing.
- **Non-root Docker**: Container runs as UID 1001 (`appuser`).

---

## License

Proprietary — © Viskotu. All rights reserved.
