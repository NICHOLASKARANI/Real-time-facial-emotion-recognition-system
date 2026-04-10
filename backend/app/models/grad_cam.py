import torch
import torch.nn.functional as F
import numpy as np
import cv2
from typing import Tuple, Optional

class GradCAM:
    """Gradient-weighted Class Activation Mapping for model explainability"""
    
    def __init__(self, model, target_layer='layer4'):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        self._register_hooks()
    
    def _register_hooks(self):
        """Register forward and backward hooks"""
        def forward_hook(module, input, output):
            self.activations = output
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]
        
        # Find target layer
        target_module = None
        for name, module in self.model.named_modules():
            if name == self.target_layer:
                target_module = module
                break
        
        if target_module:
            target_module.register_forward_hook(forward_hook)
            target_module.register_backward_hook(backward_hook)
    
    def generate_cam(self, input_tensor, target_class=None):
        """Generate Grad-CAM heatmap"""
        self.model.eval()
        
        # Forward pass
        output = self.model(input_tensor)
        
        if target_class is None:
            target_class = output.argmax().item()
        
        # Zero gradients
        self.model.zero_grad()
        
        # Backward pass for target class
        one_hot = torch.zeros_like(output)
        one_hot[0][target_class] = 1
        output.backward(gradient=one_hot)
        
        # Calculate weights
        gradients = self.gradients.detach().cpu().numpy()[0]
        activations = self.activations.detach().cpu().numpy()[0]
        
        weights = np.mean(gradients, axis=(1, 2))
        
        # Weighted combination
        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i]
        
        # ReLU and normalize
        cam = np.maximum(cam, 0)
        cam = cv2.resize(cam, (224, 224))
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        return cam
    
    def overlay_heatmap(self, image, cam, alpha=0.5):
        """Overlay heatmap on original image"""
        # Convert to uint8 and colormap
        heatmap = cv2.applyColorMap(np.uint8(cam * 255), cv2.COLORMAP_JET)
        
        # Resize heatmap to match image
        heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
        
        # Overlay
        overlay = cv2.addWeighted(image, 1 - alpha, heatmap, alpha, 0)
        
        return overlay
    
    def generate_explanation(self, image_tensor, original_image):
        """Generate complete explanation with heatmap"""
        cam = self.generate_cam(image_tensor)
        overlay = self.overlay_heatmap(original_image, cam)
        
        return {
            'heatmap': cam,
            'overlay': overlay,
            'attention_regions': self._extract_attention_regions(cam)
        }
    
    def _extract_attention_regions(self, cam, threshold=0.7):
        """Extract regions with high attention"""
        high_attention = cam > threshold
        
        # Find contours of high attention regions
        contours, _ = cv2.findContours(
            np.uint8(high_attention * 255), 
            cv2.RETR_EXTERNAL, 
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        regions = []
        for contour in contours:
            if cv2.contourArea(contour) > 100:
                x, y, w, h = cv2.boundingRect(contour)
                regions.append({
                    'bbox': [int(x), int(y), int(w), int(h)],
                    'area': float(cv2.contourArea(contour))
                })
        
        return regions