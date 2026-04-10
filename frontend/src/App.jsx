import React, { useState, useEffect } from 'react';
import { ThemeProvider, createTheme } from '@mui/material/styles';
import CssBaseline from '@mui/material/CssBaseline';
import Container from '@mui/material/Container';
import AppBar from '@mui/material/AppBar';
import Toolbar from '@mui/material/Toolbar';
import Typography from '@mui/material/Typography';
import Tabs from '@mui/material/Tabs';
import Tab from '@mui/material/Tab';
import Box from '@mui/material/Box';
import WebcamFeed from './components/WebcamFeed';
import EmotionDashboard from './components/EmotionDashboard';
import AnalyticsChart from './components/AnalyticsChart';

const theme = createTheme({
  palette: {
    mode: 'dark',
    primary: {
      main: '#7c3aed',
    },
    secondary: {
      main: '#10b981',
    },
    background: {
      default: '#0f172a',
      paper: '#1e293b',
    },
  },
});

function App() {
  const [tabValue, setTabValue] = useState(0);
  const [emotionHistory, setEmotionHistory] = useState([]);
  const [currentEmotions, setCurrentEmotions] = useState([]);

  const handleTabChange = (event, newValue) => {
    setTabValue(newValue);
  };

  const handleEmotionUpdate = (faces) => {
    setCurrentEmotions(faces);
    
    // Update history for analytics
    faces.forEach(face => {
      setEmotionHistory(prev => [...prev, {
        timestamp: Date.now(),
        emotion: face.emotion,
        confidence: face.confidence,
        faceId: face.face_id
      }]);
    });
    
    // Keep only last 1000 records
    if (emotionHistory.length > 1000) {
      setEmotionHistory(prev => prev.slice(-1000));
    }
  };

  return (
    <ThemeProvider theme={theme}>
      <CssBaseline />
      
      <AppBar position="static" elevation={0}>
        <Toolbar>
          <Typography variant="h6" component="div" sx={{ flexGrow: 1 }}>
            🎭 Real-Time Facial Emotion Recognition System
          </Typography>
          <Typography variant="body2" color="text.secondary">
            Powered by Deep Learning
          </Typography>
        </Toolbar>
      </AppBar>
      
      <Container maxWidth="xl" sx={{ mt: 3 }}>
        <Box sx={{ borderBottom: 1, borderColor: 'divider', mb: 3 }}>
          <Tabs value={tabValue} onChange={handleTabChange}>
            <Tab label="Live Camera" />
            <Tab label="Analytics Dashboard" />
            <Tab label="About" />
          </Tabs>
        </Box>
        
        {tabValue === 0 && (
          <WebcamFeed onEmotionUpdate={handleEmotionUpdate} />
        )}
        
        {tabValue === 1 && (
          <Box>
            <EmotionDashboard currentEmotions={currentEmotions} />
            <AnalyticsChart emotionHistory={emotionHistory} />
          </Box>
        )}
        
        {tabValue === 2 && (
          <Box sx={{ p: 3 }}>
            <Typography variant="h4" gutterBottom>
              About This System
            </Typography>
            <Typography variant="body1" paragraph>
              This real-time facial emotion recognition system uses deep learning to detect 
              and classify human emotions from facial expressions in real-time.
            </Typography>
            <Typography variant="h6" gutterBottom sx={{ mt: 2 }}>
              Features:
            </Typography>
            <ul>
              <li>Real-time face detection using MTCNN</li>
              <li>Emotion classification with ResNet50 (7 emotions)</li>
              <li>Temporal emotion tracking with LSTM</li>
              <li>Multi-face simultaneous detection</li>
              <li>Grad-CAM visualization for explainability</li>
              <li>Optimized inference with ONNX/TensorRT</li>
            </ul>
            <Typography variant="h6" gutterBottom sx={{ mt: 2 }}>
              Technologies:
            </Typography>
            <ul>
              <li>Backend: FastAPI, PyTorch, ONNX</li>
              <li>Frontend: React, Material-UI, WebRTC</li>
              <li>Deployment: Docker, Nginx</li>
            </ul>
          </Box>
        )}
      </Container>
    </ThemeProvider>
  );
}

export default App;