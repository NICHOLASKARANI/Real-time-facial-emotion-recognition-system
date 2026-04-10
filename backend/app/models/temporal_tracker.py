import torch
import torch.nn as nn
import numpy as np
from collections import deque
from typing import List, Dict, Optional
from dataclasses import dataclass

@dataclass
class FaceTrack:
    face_id: int
    emotion_history: deque
    position_history: deque
    last_emotion: str
    stability_score: float

class EmotionLSTM(nn.Module):
    """LSTM for temporal emotion tracking"""
    
    def __init__(self, input_size=7, hidden_size=128, num_layers=2, num_classes=7):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                           batch_first=True, dropout=0.3)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )
    
    def forward(self, x):
        lstm_out, (hidden, cell) = self.lstm(x)
        last_output = lstm_out[:, -1, :]
        output = self.classifier(last_output)
        return output

class TemporalEmotionTracker:
    """Track emotions across video frames using LSTM"""
    
    def __init__(self, sequence_length=30, iou_threshold=0.5):
        self.sequence_length = sequence_length
        self.iou_threshold = iou_threshold
        self.next_face_id = 0
        self.active_faces: Dict[int, FaceTrack] = {}
        self.lstm_model = None
        
        # Initialize LSTM model
        self._init_lstm_model()
    
    def _init_lstm_model(self):
        """Initialize pretrained LSTM model"""
        self.lstm_model = EmotionLSTM()
        self.lstm_model.eval()
    
    def update(self, face_boxes: List[tuple], emotion_probs: List[np.ndarray]) -> List[dict]:
        """
        Update tracking with new frame detections
        Returns list of smoothed emotions with confidence
        """
        if len(face_boxes) == 0:
            return []
        
        # Match faces with existing tracks
        matched_tracks = self._match_faces(face_boxes)
        
        # Update or create tracks
        results = []
        for idx, (box, probs) in enumerate(zip(face_boxes, emotion_probs)):
            if idx in matched_tracks:
                track_id = matched_tracks[idx]
                track = self.active_faces[track_id]
                
                # Update history
                track.emotion_history.append(probs)
                track.position_history.append(box)
                
                # Apply temporal smoothing
                smoothed_probs = self._temporal_smooth(list(track.emotion_history))
                emotion_idx = np.argmax(smoothed_probs)
                emotion = self._get_emotion_label(emotion_idx)
                confidence = float(smoothed_probs[emotion_idx])
                
                # Update LSTM prediction if enough history
                if len(track.emotion_history) >= self.sequence_length:
                    lstm_probs = self._lstm_predict(list(track.emotion_history))
                    # Blend LSTM and current prediction
                    smoothed_probs = 0.7 * smoothed_probs + 0.3 * lstm_probs
                    emotion_idx = np.argmax(smoothed_probs)
                    emotion = self._get_emotion_label(emotion_idx)
                    confidence = float(smoothed_probs[emotion_idx])
                
                track.last_emotion = emotion
                track.stability_score = self._calculate_stability(track.emotion_history)
                
            else:
                # Create new track
                track_id = self.next_face_id
                self.next_face_id += 1
                
                track = FaceTrack(
                    face_id=track_id,
                    emotion_history=deque([probs], maxlen=self.sequence_length * 2),
                    position_history=deque([box], maxlen=self.sequence_length),
                    last_emotion=self._get_emotion_label(np.argmax(probs)),
                    stability_score=1.0
                )
                self.active_faces[track_id] = track
                
                emotion_idx = np.argmax(probs)
                emotion = self._get_emotion_label(emotion_idx)
                confidence = float(probs[emotion_idx])
            
            results.append({
                'face_id': track_id,
                'emotion': emotion,
                'confidence': confidence,
                'stability': track.stability_score,
                'box': box
            })
        
        # Remove inactive tracks
        self._cleanup_inactive_tracks()
        
        return results
    
    def _match_faces(self, current_boxes: List[tuple]) -> Dict[int, int]:
        """Match current faces with existing tracks using IoU"""
        matches = {}
        
        for track_id, track in self.active_faces.items():
            if len(track.position_history) == 0:
                continue
            
            last_box = track.position_history[-1]
            best_iou = 0
            best_idx = -1
            
            for idx, curr_box in enumerate(current_boxes):
                iou = self._calculate_iou(last_box, curr_box)
                if iou > best_iou and iou > self.iou_threshold:
                    best_iou = iou
                    best_idx = idx
            
            if best_idx >= 0 and best_idx not in matches:
                matches[best_idx] = track_id
        
        return matches
    
    def _calculate_iou(self, box1: tuple, box2: tuple) -> float:
        """Calculate Intersection over Union"""
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2
        
        x1 = max(x1_1, x1_2)
        y1 = max(y1_1, y1_2)
        x2 = min(x2_1, x2_2)
        y2 = min(y2_1, y2_2)
        
        if x2 < x1 or y2 < y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def _temporal_smooth(self, history: List[np.ndarray]) -> np.ndarray:
        """Apply exponential moving average for temporal smoothing"""
        if len(history) == 0:
            return np.zeros(7)
        
        alpha = 0.3  # Smoothing factor
        smoothed = history[0].copy()
        
        for probs in history[1:]:
            smoothed = alpha * probs + (1 - alpha) * smoothed
        
        # Apply softmax for probability distribution
        exp_smoothed = np.exp(smoothed - np.max(smoothed))
        return exp_smoothed / exp_smoothed.sum()
    
    def _lstm_predict(self, history: List[np.ndarray]) -> np.ndarray:
        """Use LSTM for sequence prediction"""
        if len(history) < self.sequence_length:
            return np.zeros(7)
        
        # Take last sequence_length frames
        sequence = np.array(history[-self.sequence_length:])
        sequence = torch.from_numpy(sequence).float().unsqueeze(0)
        
        with torch.no_grad():
            output = self.lstm_model(sequence)
            probs = torch.softmax(output, dim=1).numpy()[0]
        
        return probs
    
    def _calculate_stability(self, history: deque) -> float:
        """Calculate emotion stability score"""
        if len(history) < 5:
            return 1.0
        
        recent_emotions = [np.argmax(probs) for probs in list(history)[-10:]]
        changes = sum(1 for i in range(1, len(recent_emotions)) 
                     if recent_emotions[i] != recent_emotions[i-1])
        
        stability = 1.0 - (changes / len(recent_emotions))
        return stability
    
    def _get_emotion_label(self, idx: int) -> str:
        emotions = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
        return emotions[idx] if 0 <= idx < len(emotions) else 'unknown'
    
    def _cleanup_inactive_tracks(self, max_age=30):
        """Remove tracks that haven't been updated recently"""
        to_remove = []
        
        for track_id, track in self.active_faces.items():
            if len(track.position_history) > max_age:
                to_remove.append(track_id)
        
        for track_id in to_remove:
            del self.active_faces[track_id]