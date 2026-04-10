from fastapi import FastAPI, File, UploadFile, HTTPException, WebSocket
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np
import base64
from typing import List
import asyncio
from loguru import logger

from ..services.inference_service import InferenceService
from ..services.analytics_service import AnalyticsService

app = FastAPI(title="Facial Emotion Recognition API")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize services
inference_service = InferenceService()
analytics_service = AnalyticsService()

@app.on_event("startup")
async def startup_event():
    logger.info("Starting Emotion Recognition API...")
    await analytics_service.initialize()

@app.get("/")
async def root():
    return {"message": "Facial Emotion Recognition API", "status": "running"}

@app.post("/predict/image")
async def predict_image(file: UploadFile = File(...), explain: bool = False):
    """Predict emotions from uploaded image"""
    # Read image
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image")
    
    # Process frame
    result = await inference_service.process_frame(image, explain)
    
    # Log to analytics
    await analytics_service.log_prediction(result)
    
    # Convert annotated frame to base64
    _, buffer = cv2.imencode('.jpg', result['annotated_frame'])
    annotated_base64 = base64.b64encode(buffer).decode('utf-8')
    
    return JSONResponse({
        'success': True,
        'faces': result['faces'],
        'face_count': result['face_count'],
        'annotated_image': annotated_base64
    })

@app.post("/predict/batch")
async def predict_batch(files: List[UploadFile] = File(...)):
    """Predict emotions for batch of images"""
    results = []
    
    for file in files:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is not None:
            result = await inference_service.process_frame(image)
            results.append({
                'filename': file.filename,
                'faces': result['faces'],
                'face_count': result['face_count']
            })
    
    return JSONResponse({'success': True, 'results': results})

@app.websocket("/ws/video")
async def websocket_video(websocket: WebSocket):
    """WebSocket endpoint for real-time video streaming"""
    await websocket.accept()
    logger.info("WebSocket connected")
    
    try:
        while True:
            # Receive frame
            data = await websocket.receive_bytes()
            nparr = np.frombuffer(data, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if frame is None:
                continue
            
            # Process frame
            result = await inference_service.process_frame(frame)
            
            # Encode result
            _, buffer = cv2.imencode('.jpg', result['annotated_frame'])
            frame_base64 = base64.b64encode(buffer).decode('utf-8')
            
            # Send result
            await websocket.send_json({
                'frame': frame_base64,
                'faces': result['faces'],
                'face_count': result['face_count']
            })
            
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
    finally:
        await websocket.close()

@app.get("/video_feed")
async def video_feed():
    """MJPEG stream endpoint"""
    async def generate():
        cap = cv2.VideoCapture(0)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            result = await inference_service.process_frame(frame)
            
            # Encode frame
            _, buffer = cv2.imencode('.jpg', result['annotated_frame'])
            frame_bytes = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            
            await asyncio.sleep(0.033)  # ~30 FPS
        
        cap.release()
    
    return StreamingResponse(generate(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/analytics")
async def get_analytics(time_range: str = "hour"):
    """Get analytics data"""
    analytics = await analytics_service.get_analytics(time_range)
    return JSONResponse(analytics)

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        'status': 'healthy',
        'services': {
            'face_detector': 'active',
            'emotion_model': 'loaded',
            'websocket': 'ready'
        }
    }