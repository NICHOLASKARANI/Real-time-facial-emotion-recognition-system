import React, { useRef, useEffect, useState } from 'react';
import Webcam from 'react-webcam';
import { Card, CardContent, Typography, Box, Grid, Chip, IconButton, Alert } from '@mui/material';
import { PlayArrow, Stop, FlipCameraIos, Psychology } from '@mui/icons-material';
import { motion, AnimatePresence } from 'framer-motion';

const WebcamFeed = ({ onEmotionUpdate }) => {
  const webcamRef = useRef(null);
  const wsRef = useRef(null);
  const [isStreaming, setIsStreaming] = useState(false);
  const [faces, setFaces] = useState([]);
  const [error, setError] = useState(null);
  const [showGradCAM, setShowGradCAM] = useState(false);
  const [processedFrame, setProcessedFrame] = useState(null);

  const emotionColors = {
    happy: '#10b981',
    sad: '#3b82f6',
    angry: '#ef4444',
    fear: '#8b5cf6',
    surprise: '#f59e0b',
    neutral: '#6b7280',
    disgust: '#ec489a'
  };

  useEffect(() => {
    if (isStreaming) {
      connectWebSocket();
    } else {
      if (wsRef.current) {
        wsRef.current.close();
      }
    }
    
    return () => {
      if (wsRef.current) {
        wsRef.current.close();
      }
    };
  }, [isStreaming]);

  const connectWebSocket = () => {
    const ws = new WebSocket('ws://localhost:8000/ws/video');
    wsRef.current = ws;
    
    ws.onopen = () => {
      console.log('WebSocket connected');
      setError(null);
      sendFrame();
    };
    
    ws.onmessage = (event) => {
      const data = JSON.parse(event.data);
      setProcessedFrame(`data:image/jpeg;base64,${data.frame}`);
      setFaces(data.faces);
      onEmotionUpdate(data.faces);
    };
    
    ws.onerror = (error) => {
      console.error('WebSocket error:', error);
      setError('Failed to connect to emotion recognition server');
      setIsStreaming(false);
    };
    
    ws.onclose = () => {
      console.log('WebSocket disconnected');
    };
  };
  
  const sendFrame = () => {
    if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
      return;
    }
    
    if (webcamRef.current) {
      const imageSrc = webcamRef.current.getScreenshot();
      if (imageSrc) {
        // Convert base64 to blob
        const byteString = atob(imageSrc.split(',')[1]);
        const mimeString = imageSrc.split(',')[0].split(':')[1].split(';')[0];
        const ab = new ArrayBuffer(byteString.length);
        const ia = new Uint8Array(ab);
        
        for (let i = 0; i < byteString.length; i++) {
          ia[i] = byteString.charCodeAt(i);
        }
        
        const blob = new Blob([ab], { type: mimeString });
        wsRef.current.send(blob);
      }
    }
    
    // Send next frame after 33ms (~30 FPS)
    setTimeout(sendFrame, 33);
  };
  
  const startStreaming = () => {
    setIsStreaming(true);
  };
  
  const stopStreaming = () => {
    setIsStreaming(false);
  };

  return (
    <Box>
      <Card elevation={3}>
        <CardContent>
          <Box display="flex" justifyContent="space-between" alignItems="center" mb={2}>
            <Typography variant="h5" component="h2">
              Real-Time Emotion Detection
            </Typography>
            <Box>
              <IconButton 
                onClick={() => setShowGradCAM(!showGradCAM)}
                color={showGradCAM ? 'primary' : 'default'}
              >
                <Psychology />
              </IconButton>
              {!isStreaming ? (
                <IconButton onClick={startStreaming} color="primary">
                  <PlayArrow />
                </IconButton>
              ) : (
                <IconButton onClick={stopStreaming} color="error">
                  <Stop />
                </IconButton>
              )}
            </Box>
          </Box>
          
          {error && (
            <Alert severity="error" sx={{ mb: 2 }}>
              {error}
            </Alert>
          )}
          
          <Grid container spacing={2}>
            <Grid item xs={12} md={9}>
              <Box position="relative">
                {!isStreaming ? (
                  <Webcam
                    ref={webcamRef}
                    screenshotFormat="image/jpeg"
                    width="100%"
                    height="auto"
                    videoConstraints={{
                      width: 1280,
                      height: 720,
                      facingMode: "user"
                    }}
                  />
                ) : processedFrame ? (
                  <img 
                    src={processedFrame} 
                    alt="Processed frame"
                    style={{ width: '100%', height: 'auto', borderRadius: 8 }}
                  />
                ) : (
                  <Box 
                    display="flex" 
                    alignItems="center" 
                    justifyContent="center"
                    height={400}
                    bgcolor="grey.900"
                    borderRadius={2}
                  >
                    <Typography color="text.secondary">
                      Starting camera...
                    </Typography>
                  </Box>
                )}
              </Box>
            </Grid>
            
            <Grid item xs={12} md={3}>
              <Card variant="outlined" sx={{ height: '100%' }}>
                <CardContent>
                  <Typography variant="h6" gutterBottom>
                    Detected Emotions
                  </Typography>
                  
                  {faces.length === 0 ? (
                    <Typography color="text.secondary" align="center" sx={{ py: 4 }}>
                      No faces detected
                    </Typography>
                  ) : (
                    <AnimatePresence>
                      {faces.map((face, idx) => (
                        <motion.div
                          key={face.face_id}
                          initial={{ opacity: 0, y: 20 }}
                          animate={{ opacity: 1, y: 0 }}
                          exit={{ opacity: 0, y: -20 }}
                          transition={{ delay: idx * 0.1 }}
                        >
                          <Box 
                            sx={{ 
                              mb: 2, 
                              p: 1.5, 
                              bgcolor: 'background.paper',
                              borderRadius: 2,
                              borderLeft: `4px solid ${emotionColors[face.emotion] || '#6b7280'}`
                            }}
                          >
                            <Typography variant="body2" color="text.secondary">
                              Face {face.face_id}
                            </Typography>
                            <Typography variant="h6" sx={{ color: emotionColors[face.emotion] }}>
                              {face.emotion.toUpperCase()}
                            </Typography>
                            <Box display="flex" justifyContent="space-between" alignItems="center" mt={1}>
                              <Typography variant="caption">
                                Confidence: {(face.confidence * 100).toFixed(1)}%
                              </Typography>
                              <Chip 
                                label={`Stability: ${(face.stability * 100).toFixed(0)}%`}
                                size="small"
                                color={face.stability > 0.7 ? 'success' : 'warning'}
                              />
                            </Box>
                          </Box>
                        </motion.div>
                      ))}
                    </AnimatePresence>
                  )}
                  
                  {faces.length > 0 && (
                    <Box mt={2} pt={2} borderTop={1} borderColor="divider">
                      <Typography variant="caption" color="text.secondary">
                        Total faces: {faces.length}
                      </Typography>
                    </Box>
                  )}
                </CardContent>
              </Card>
            </Grid>
          </Grid>
        </CardContent>
      </Card>
    </Box>
  );
};

export default WebcamFeed;