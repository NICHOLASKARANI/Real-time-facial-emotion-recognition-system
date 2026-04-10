from fastapi import FastAPI, File, UploadFile, WebSocket
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np
import base64
from typing import List
import asyncio
from loguru import logger

# Import face detector (create this file next)
import sys
sys.path.append('C:\\Users\\HomePC\\Desktop\\facial-emotion-recognition\\backend')

# Simple face detection function (temporary until we create the module)
def simple_face_detection(image):
    """Simple face detection using OpenCV Haar cascade"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    
    result = []
    for (x, y, w, h) in faces:
        result.append({
            'box': [x, y, w, h],
            'confidence': 0.95  # Haar cascade doesn't provide confidence
        })
    return result

def draw_faces(image, faces):
    img_copy = image.copy()
    for face in faces:
        x, y, w, h = face['box']
        cv2.rectangle(img_copy, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(img_copy, f"Face", (x, y - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    return img_copy

app = FastAPI(title="Facial Emotion Recognition API")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    return {"message": "Facial Emotion Recognition API", "status": "running"}

@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "emotion-recognition"}

@app.post("/detect")
async def detect_faces(file: UploadFile = File(...)):
    """Detect faces in uploaded image"""
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if image is None:
        return JSONResponse({"error": "Invalid image"}, status_code=400)
    
    faces = simple_face_detection(image)
    annotated = draw_faces(image, faces)
    
    # Encode result
    _, buffer = cv2.imencode('.jpg', annotated)
    annotated_base64 = base64.b64encode(buffer).decode('utf-8')
    
    return JSONResponse({
        "success": True,
        "face_count": len(faces),
        "faces": [{"bbox": f['box']} for f in faces],
        "annotated_image": annotated_base64
    })

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    logger.info("WebSocket connected")
    
    try:
        while True:
            data = await websocket.receive_bytes()
            nparr = np.frombuffer(data, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if frame is not None:
                faces = simple_face_detection(frame)
                annotated = draw_faces(frame, faces)
                
                _, buffer = cv2.imencode('.jpg', annotated)
                frame_base64 = base64.b64encode(buffer).decode('utf-8')
                
                await websocket.send_json({
                    "frame": frame_base64,
                    "face_count": len(faces)
                })
    
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
    finally:
        await websocket.close()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)