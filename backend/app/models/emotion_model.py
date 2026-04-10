import torch
import torch.nn as nn
import torchvision.models as models
import onnx
import onnxruntime as ort
import numpy as np
from pathlib import Path
from loguru import logger

class EmotionResNet50(nn.Module):
    """ResNet50 based emotion recognition model with attention"""
    
    def __init__(self, num_classes=7, pretrained=True):
        super().__init__()
        # Load pretrained ResNet50
        self.backbone = models.resnet50(weights='IMAGENET1K_V1' if pretrained else None)
        
        # Replace the final fully connected layer
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        
        # Add attention mechanism
        self.attention = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Linear(512, in_features),
            nn.Sigmoid()
        )
        
        # Custom classifier
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, x):
        features = self.backbone(x)
        attention_weights = self.attention(features)
        attended_features = features * attention_weights
        output = self.classifier(attended_features)
        return output

class EmotionModelOptimizer:
    """Handle model optimization and inference"""
    
    def __init__(self, model_path=None, use_onnx=True, use_tensorrt=False):
        self.use_onnx = use_onnx
        self.use_tensorrt = use_tensorrt
        self.session = None
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        if model_path and model_path.exists():
            self.load_model(model_path)
    
    def load_model(self, model_path):
        """Load optimized model"""
        if self.use_tensorrt and self._check_tensorrt():
            self._load_tensorrt(model_path)
        elif self.use_onnx:
            self._load_onnx(model_path)
        else:
            self._load_pytorch(model_path)
    
    def _load_onnx(self, model_path):
        """Load ONNX optimized model"""
        onnx_path = model_path.with_suffix('.onnx')
        if not onnx_path.exists():
            self._export_to_onnx(model_path, onnx_path)
        
        # Use CPU or CUDA execution provider
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] \
                    if torch.cuda.is_available() else ['CPUExecutionProvider']
        
        self.session = ort.InferenceSession(
            str(onnx_path), 
            providers=providers
        )
        logger.info(f"Loaded ONNX model from {onnx_path}")
    
    def _export_to_onnx(self, pytorch_path, onnx_path):
        """Export PyTorch model to ONNX"""
        model = EmotionResNet50(num_classes=7)
        model.load_state_dict(torch.load(pytorch_path, map_location='cpu'))
        model.eval()
        
        dummy_input = torch.randn(1, 3, 224, 224)
        
        torch.onnx.export(
            model, dummy_input, onnx_path,
            export_params=True,
            opset_version=14,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
        )
        logger.info(f"Exported model to ONNX: {onnx_path}")
    
    def _load_tensorrt(self, model_path):
        """Load TensorRT optimized model"""
        try:
            import tensorrt as trt
            engine_path = model_path.with_suffix('.engine')
            
            if not engine_path.exists():
                self._build_tensorrt_engine(model_path, engine_path)
            
            # Load TensorRT engine
            with open(engine_path, 'rb') as f:
                runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
                self.engine = runtime.deserialize_cuda_engine(f.read())
            
            self.context = self.engine.create_execution_context()
            logger.info(f"Loaded TensorRT engine from {engine_path}")
        except ImportError:
            logger.warning("TensorRT not available, falling back to ONNX")
            self._load_onnx(model_path)
    
    def predict(self, image):
        """Run inference on single image"""
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image).float()
        
        if len(image.shape) == 3:
            image = image.unsqueeze(0)
        
        if self.session:
            # ONNX inference
            input_name = self.session.get_inputs()[0].name
            output = self.session.run(None, {input_name: image.numpy()})[0]
        else:
            # PyTorch inference
            with torch.no_grad():
                output = self.model(image.to(self.device))
                output = output.cpu().numpy()
        
        return output
    
    def predict_batch(self, images):
        """Run inference on batch of images"""
        if isinstance(images, list):
            images = np.stack(images)
        
        if self.session:
            input_name = self.session.get_inputs()[0].name
            outputs = self.session.run(None, {input_name: images})[0]
        else:
            with torch.no_grad():
                outputs = self.model(torch.from_numpy(images).to(self.device))
                outputs = outputs.cpu().numpy()
        
        return outputs
    
    def _check_tensorrt(self):
        try:
            import tensorrt
            return True
        except ImportError:
            return False