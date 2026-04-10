import os
from dataclasses import dataclass
from pathlib import Path

@dataclass
class Config:
    # Paths
    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
    MODEL_DIR: Path = BASE_DIR / "models_export"
    DATA_DIR: Path = BASE_DIR / "data"
    
    # Model settings
    EMOTION_CLASSES: list = None
    IMG_SIZE: int = 224
    SEQUENCE_LENGTH: int = 30  # For LSTM temporal tracking
    
    # Face detection
    MTCNN_THRESHOLD: float = 0.95
    MIN_FACE_SIZE: int = 60
    
    # Inference
    CONFIDENCE_THRESHOLD: float = 0.6
    BATCH_SIZE: int = 4
    USE_ONNX: bool = True
    USE_TENSORRT: bool = False
    
    # Server
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    WS_PORT: int = 8001
    
    def __post_init__(self):
        self.EMOTION_CLASSES = [
            'angry', 'disgust', 'fear', 'happy', 
            'neutral', 'sad', 'surprise'
        ]
        self.MODEL_DIR.mkdir(exist_ok=True, parents=True)
        self.DATA_DIR.mkdir(exist_ok=True, parents=True)

config = Config()