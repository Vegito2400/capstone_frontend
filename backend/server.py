from fastapi import FastAPI, APIRouter, UploadFile, File, HTTPException
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
import os
import logging
from pathlib import Path
from pydantic import BaseModel, Field, ConfigDict
from typing import List, Dict, Optional
from PIL import Image
import uuid
from datetime import datetime, timezone
import base64
import io
from contextlib import asynccontextmanager

ROOT_DIR = Path(__file__).resolve().parent
load_dotenv(ROOT_DIR / ".env")

import ela
import forensics
import model_service

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB, matches frontend limit
ALLOWED_UPLOADS = {
    ".png": ({"image/png"}, "PNG"),
    ".jpg": ({"image/jpeg", "image/jpg"}, "JPEG"),
    ".jpeg": ({"image/jpeg", "image/jpg"}, "JPEG"),
    ".webp": ({"image/webp"}, "WEBP"),
}

# MongoDB connection
mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    client.close()


# Create the main app without a prefix
app = FastAPI(lifespan=lifespan)

# Create a router with the /api prefix
api_router = APIRouter(prefix="/api")


# Define Models
class StatusCheck(BaseModel):
    model_config = ConfigDict(extra="ignore")  # Ignore MongoDB's _id field
    
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    client_name: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

class StatusCheckCreate(BaseModel):
    client_name: str


class Probabilities(BaseModel):
    fake: float
    real: float


class AnalysisResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    filename: str
    prediction: str
    confidence: float
    probabilities: Probabilities
    verificationId: str
    timestamp: str
    summary: str
    features: Dict[str, float]
    elaImage: str
    gradcamOriginal: Optional[str] = ""
    gradcamEla: Optional[str] = ""


# Add your routes to the router instead of directly to app
@api_router.get("/")
async def root():
    return {"message": "Hello World"}

@api_router.post("/status", response_model=StatusCheck)
async def create_status_check(input: StatusCheckCreate):
    status_dict = input.model_dump()
    status_obj = StatusCheck(**status_dict)
    
    # Convert to dict and serialize datetime to ISO string for MongoDB
    doc = status_obj.model_dump()
    doc['timestamp'] = doc['timestamp'].isoformat()
    
    _ = await db.status_checks.insert_one(doc)
    return status_obj

@api_router.get("/status", response_model=List[StatusCheck])
async def get_status_checks():
    # Exclude MongoDB's _id field from the query results
    status_checks = await db.status_checks.find({}, {"_id": 0}).to_list(1000)
    
    # Convert ISO string timestamps back to datetime objects
    for check in status_checks:
        if isinstance(check['timestamp'], str):
            check['timestamp'] = datetime.fromisoformat(check['timestamp'])
    
    return status_checks


@api_router.post("/analyze", response_model=AnalysisResult)
async def analyze_image(file: UploadFile = File(...)):
    """
    Accepts one medical image, runs ELA + forensic feature extraction, and
    returns an authenticity prediction. Image bytes are processed in memory
    only and are never written to disk or stored — only the resulting
    metadata is persisted, matching the "images are not retained" promise
    shown in the UI.
    """
    suffix = Path(file.filename or "").suffix.lower()
    allowed = ALLOWED_UPLOADS.get(suffix)
    if allowed is None or file.content_type not in allowed[0]:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Please upload a PNG, JPG, JPEG or WEBP image with a matching file type.",
        )

    chunks = []
    total_bytes = 0
    while True:
        chunk = await file.read(min(1024 * 1024, MAX_UPLOAD_BYTES + 1 - total_bytes))
        if not chunk:
            break
        chunks.append(chunk)
        total_bytes += len(chunk)
        if total_bytes > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=400, detail="File exceeds the maximum supported size of 25 MB.")
    file_bytes = b"".join(chunks)

    try:
        with Image.open(io.BytesIO(file_bytes)) as decoded_image:
            actual_format = decoded_image.format
        image = forensics.load_image(file_bytes)
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read this file as an image.")
    if actual_format != allowed[1]:
        raise HTTPException(status_code=400, detail="File extension and content type do not match the image format.")

    # Generate the visual ELA map with the dedicated ELA module. The map is
    # processed and returned in memory only; no uploaded image is retained.
    ela_image = ela.generate_ela_image(image)
    features = forensics.compute_forensic_features(image, ela_image)
    prediction = model_service.predict(image, ela_image, features)

    ela_buffer = io.BytesIO()
    ela_image.save(ela_buffer, format="PNG", optimize=True)
    ela_data_url = "data:image/png;base64," + base64.b64encode(ela_buffer.getvalue()).decode("ascii")

    # Convert GradCAM PIL images to base64 data URLs (empty string if unavailable)
    def _pil_to_data_url(img) -> str:
        if img is None:
            return ""
        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True)
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    gradcam_orig_url = _pil_to_data_url(prediction.get("gradcam_orig"))
    gradcam_ela_url  = _pil_to_data_url(prediction.get("gradcam_ela"))

    result = AnalysisResult(
        filename=file.filename or "upload",
        prediction=prediction["prediction"],
        confidence=prediction["confidence"],
        probabilities=Probabilities(**prediction["probabilities"]),
        verificationId=f"MT-VER-{uuid.uuid4().hex[:8].upper()}",
        timestamp=datetime.now(timezone.utc).isoformat(),
        summary=prediction["summary"],
        features=features,
        elaImage=ela_data_url,
        gradcamOriginal=gradcam_orig_url,
        gradcamEla=gradcam_ela_url,
    )

    # MongoDB persistence disabled temporarily so the API can be
    # tested without a MongoDB server running on localhost:27017.
    #
    # doc = result.model_dump()
    # await db.analyses.insert_one(doc)

    return result


@api_router.get("/analyze/{verification_id}", response_model=AnalysisResult)
async def get_analysis(verification_id: str):
    doc = await db.analyses.find_one({"verificationId": verification_id}, {"_id": 0})
    if not doc:
        raise HTTPException(status_code=404, detail="No analysis found for that verification ID.")
    return doc

# Include the router in the main app
app.include_router(api_router)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

