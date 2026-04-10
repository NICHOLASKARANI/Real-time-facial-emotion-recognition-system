import asyncio
import numpy as np
from typing import List, Dict, Any
from concurrent.futures import ThreadPoolExecutor
import cv2
from loguru import logger

from ..models.emotion_model import EmotionModelOptimizer
from ..models.face_detector import FaceDetector
from ..models.temporal_tracker import TemporalEmotionTracker
from ..models.grad_cam import GradCAM
from ..utils.config import config

class InferenceService:
    """Main inference service orchestrating all components"""
    
    def __init__(self):
        self.face_detector = FaceDetector(
            min_face_size=config.MIN_FACE_SIZE,
            threshold=config.MTCNN_THRESHOLD
        )
        self.emotion_model = EmotionModelOptimizer(
            model_path=config.MODEL_DIR / "emotion_model.pth",
            use_onnx=config.USE_ONNX,
            use_tensorrt=config.USE_TENSORRT
        )
        self.temporal_tracker = TemporalEmotionTracker(
            sequence_length=config.SEQUENCE_LENGTH
        )
        self.grad_cam = None
        self.executor = ThreadPoolExecutor(max_workers=4)
        
        # Initialize Grad-CAM if model is available
        if self.emotion_model.model:
            self.grad_cam = GradCAM(self.emotion_model.model)
    
    async def process_frame(self, frame: np.ndarray, explain: bool = False) -> Dict[str, Any]:
        """Process single frame for real-time inference"""
        
        # Run face detection
        faces = await self._run_face_detection(frame)
        
        if not faces:
            return {'faces': [], 'timestamp': None}
        
        # Extract face regions
        face_regions = self.face_detector.extract_face_regions(frame, faces)
        
        if not face_regions:
            return {'faces': [], 'timestamp': None}
        
        # Batch inference for emotions
        face_images = [f['image'] for f in face_regions]
        emotion_probs = await self._run_emotion_inference(face_images)
        
        # Temporal tracking and smoothing
        face_boxes = [f['box'] for f in face_regions]
        tracked_emotions = self.temporal_tracker.update(face_boxes, emotion_probs)
        
        # Prepare results
        results = []
        for idx, (face_region, emotion_result) in enumerate(zip(face_regions, tracked_emotions)):
            result = {
                'face_id': emotion_result['face_id'],
                'emotion': emotion_result['emotion'],
                'confidence': emotion_result['confidence'],
                'stability': emotion_result['stability'],
                'bbox': face_region['box'],
                'detection_confidence': face_region['confidence']
            }
            
            # Add Grad-CAM explanation if requested
            if explain and self.grad_cam:
                explanation = await self._generate_explanation(
                    face_region['image'], frame, face_region['box']
                )
                result['explanation'] = explanation
            
            results.append(result)
        
        # Draw visualizations
        annotated_frame = self.face_detector.draw_detections(frame, faces, results)
        
        return {
            'faces': results,
            'annotated_frame': annotated_frame,
            'face_count': len(results),
            'timestamp': cv2.getTickCount() / cv2.getTickFrequency()
        }
    
    async def _run_face_detection(self, frame: np.ndarray) -> List[dict]:
        """Run face detection asynchronously"""
        loop = asyncio.get_event_loop()
        faces = await loop.run_in_executor(
            self.executor, 
            self.face_detector.detect_faces, 
            frame
        )
        return faces
    
    async def _run_emotion_inference(self, face_images: List[np.ndarray]) -> List[np.ndarray]:
        """Run emotion inference on batch of faces"""
        if not face_images:
            return []
        
        # Stack images for batch processing
        batch = np.stack(face_images)
        
        loop = asyncio.get_event_loop()
        emotion_probs = await loop.run_in_executor(
            self.executor,
            self.emotion_model.predict_batch,
            batch
        )
        
        # Apply softmax
        exp_probs = np.exp(emotion_probs - np.max(emotion_probs, axis=1, keepdims=True))
        softmax_probs = exp_probs / exp_probs.sum(axis=1, keepdims=True)
        
        return softmax_probs
    
    async def _generate_explanation(self, face_tensor, original_frame, bbox):
        """Generate Grad-CAM explanation for face region"""
        if not self.grad_cam:
            return None
        
        # Extract face region from frame
        x1, y1, x2, y2 = bbox
        face_region = original_frame[y1:y2, x1:x2]
        
        # Convert to tensor and add batch dimension
        if len(face_tensor.shape) == 3:
            face_tensor = face_tensor.unsqueeze(0)
        
        explanation = self.grad_cam.generate_explanation(
            face_tensor, face_region
        )
        
        return explanation
    
    async def process_video_stream(self, frame_generator):
        """Process video stream frames sequentially"""
        async for frame in frame_generator:
            result = await self.process_frame(frame)
            yield result