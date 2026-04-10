import cv2
import numpy as np
from mtcnn import MTCNN
from typing import List, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FaceDetector:
    def __init__(self, min_face_size=60, threshold=0.95):
        self.detector = MTCNN()
        self.min_face_size = min_face_size
        self.threshold = threshold
        
    def detect_faces(self, image: np.ndarray) -> List[dict]:
        if image is None or image.size == 0:
            return []
        
        # Convert BGR to RGB
        if len(image.shape) == 3 and image.shape[2] == 3:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            rgb_image = image
        
        try:
            faces = self.detector.detect_faces(rgb_image)
            filtered_faces = []
            
            for face in faces:
                confidence = face['confidence']
                box = face['box']
                
                if confidence >= self.threshold and box[2] >= self.min_face_size:
                    filtered_faces.append(face)
            
            logger.info(f"Detected {len(filtered_faces)} faces")
            return filtered_faces
            
        except Exception as e:
            logger.error(f"Face detection error: {e}")
            return []
    
    def draw_detections(self, image: np.ndarray, faces: List[dict]) -> np.ndarray:
        img_copy = image.copy()
        
        for face in faces:
            x, y, w, h = face['box']
            cv2.rectangle(img_copy, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Add confidence text
            confidence = face['confidence']
            cv2.putText(img_copy, f"{confidence:.2f}", (x, y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return img_copy