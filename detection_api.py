from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from ultralytics import YOLO
import requests
import io
from PIL import Image
import logging
from datetime import datetime
import sys
import traceback

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('detection_api.log')
    ]
)
logger = logging.getLogger(__name__)

# Constants
MAX_CAPACITY = 40
MAX_IMAGE_SIZE = 10 * 1024 * 1024  # 10MB
BUS_API_URL = "https://bus-api-sih.onrender.com/api/occupancy"  # Updated to your deployed Bus API

# Initialize FastAPI app
app = FastAPI(
    title="YOLO Occupancy Detection API",
    description="API for detecting and counting people in bus images using YOLOv8",
    version="2.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize YOLO model
try:
    import torch
    import os
    from ultralytics import YOLO
    
    # Monkey patch torch.load to use weights_only=False for YOLOv8
    original_load = torch.load
    
    def patched_load(*args, **kwargs):
        if 'weights_only' not in kwargs:
            kwargs['weights_only'] = False
        return original_load(*args, **kwargs)
    
    torch.load = patched_load
    
    # Use YOLOv8 nano for better performance
    model = YOLO('yolov8n.pt')  # Will download automatically if not present
    
    # Restore original torch.load
    torch.load = original_load
    
    logger.info("YOLOv8 model loaded successfully")
except Exception as e:
    logger.error(f"Failed to load YOLO model: {str(e)}")
    raise

# Track statistics
stats = {
    "total_requests": 0,
    "successful_detections": 0,
    "failed_detections": 0,
    "api_errors": 0
}

def validate_image_size(image_data: bytes) -> None:
    """Validate image size before processing."""
    if len(image_data) > MAX_IMAGE_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"Image size exceeds {MAX_IMAGE_SIZE/1024/1024}MB limit"
        )

def process_image(image_data: bytes) -> Image.Image:
    """Process image data and return PIL Image object."""
    try:
        image = Image.open(io.BytesIO(image_data))
        # Convert RGBA to RGB if necessary
        if image.mode == 'RGBA':
            background = Image.new('RGB', image.size, (255, 255, 255))
            background.paste(image, mask=image.split()[3])
            image = background
        return image
    except Exception as e:
        logger.error(f"Failed to process image: {str(e)}")
        raise HTTPException(status_code=400, detail="Invalid image format")

def count_people(image: Image.Image) -> int:
    """Run YOLO inference and count people."""
    try:
        # Run inference
        results = model(image, conf=0.25)  # Lower confidence threshold for better detection
        
        # Count people (class 0 in COCO dataset)
        person_count = 0
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    if int(box.cls) == 0:  # Person class
                        person_count += 1
        
        return person_count
    except Exception as e:
        logger.error(f"YOLO inference failed: {str(e)}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail="Failed to process image with YOLO")

def send_to_bus_api(camera_id: str, occupancy: int) -> bool:
    """Send occupancy data to the bus API."""
    data = {
        "camera_id": camera_id,
        "occupancy": occupancy,
        "capacity": MAX_CAPACITY,
        "timestamp": datetime.utcnow().isoformat()
    }
    
    try:
        response = requests.post(BUS_API_URL, json=data, timeout=10)
        response.raise_for_status()
        logger.info(f"Successfully sent data to bus API for camera {camera_id}")
        return True
    except Exception as e:
        logger.error(f"Failed to send data to bus API: {str(e)}")
        stats["api_errors"] += 1
        return False

@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "YOLO Occupancy Detection API",
        "version": "2.0.0",
        "status": "running",
        "endpoints": {
            "/health": "Health check",
            "/detect": "Detect occupancy in image",
            "/stats": "View API statistics"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model": "YOLOv8",
        "timestamp": datetime.utcnow().isoformat()
    }

@app.get("/stats")
async def get_stats():
    """Get API statistics."""
    return {
        "statistics": stats,
        "timestamp": datetime.utcnow().isoformat()
    }

@app.post("/detect")
async def detect_occupancy(
    image: UploadFile = File(...),
    camera_id: str = Query(..., description="Camera identifier")
):
    """
    Process image to detect and count people using YOLO.
    """
    stats["total_requests"] += 1
    
    try:
        # Log request
        logger.info(f"Received detection request for camera: {camera_id}")
        
        # Read and validate image
        image_data = await image.read()
        validate_image_size(image_data)
        
        # Process image
        img = process_image(image_data)
        
        # Run YOLO inference
        person_count = count_people(img)
        
        # Log detection result
        logger.info(f"Camera: {camera_id}, Detected: {person_count} people")
        
        # Send to bus API (don't wait for response)
        send_to_bus_api(camera_id, person_count)
        
        # Prepare response
        response_data = {
            "camera_id": camera_id,
            "occupancy": person_count,
            "capacity": MAX_CAPACITY,
            "status": "success",
            "timestamp": datetime.utcnow().isoformat()
        }
        
        stats["successful_detections"] += 1
        return JSONResponse(content=response_data)
        
    except HTTPException as he:
        stats["failed_detections"] += 1
        raise he
    except Exception as e:
        stats["failed_detections"] += 1
        logger.error(f"Error processing request: {str(e)}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    print("Starting YOLO Detection API on http://localhost:8000")
    print("Make sure to update the Raspberry Pi script with your computer's IP address")
    uvicorn.run(app, host="0.0.0.0", port=8000)