# ASL Sign Language Translator - Enhanced Flask Web Application

## Overview
This is an enhanced Flask-based web application for real-time American Sign Language (ASL) recognition and translation. The application uses computer vision and deep learning to translate ASL gestures into text in real-time.

## Features

### Core Features
- **Real-time ASL Recognition**: Captures live video from webcam and recognizes ASL signs
- **Hand Landmark Detection**: Uses MediaPipe for accurate hand tracking
- **Deep Learning Model**: Hybrid CNN-LSTM architecture for high accuracy
- **Live Video Feed**: Displays processed video with hand landmarks

### Enhanced Features
- **Sentence Building**: Automatically builds sentences from recognized signs
- **Word Suggestions**: Intelligent word suggestions based on current buffer
- **Text-to-Speech**: Speaks translated sentences using TTS
- **Top Predictions**: Shows top 3 predictions with confidence scores
- **Modern UI**: Beautiful, responsive interface with animations
- **Real-time Updates**: Live updates of predictions and translations

## Project Structure

```
asl_translator/
├── app.py                          # Main Flask application
├── requirements.txt                # Python dependencies
├── templates/
│   └── index.html                  # Enhanced HTML template
├── static/                         # Static assets (CSS, JS)
├── data/
│   ├── raw/                        # Raw collected images
│   └── processed/                  # Processed data (numpy arrays)
├── models/                         # Trained models
│   ├── best_model.h5               # Active model file
│   ├── class_mapping.json          # Class mapping
│   └── model_20251226_132123/      # Model checkpoint directory
├── src/                            # Source code modules
│   ├── data_collection/            # Data collection scripts
│   ├── preprocessing/              # Data preprocessing
│   ├── training/                   # Model training
│   ├── inference/                  # Real-time inference
│   └── evaluation/                 # Model evaluation
└── test/                           # Test files
    ├── app.py                      # Test application
    ├── app1.py                     # Enhanced standalone app
    └── index1.html                 # Test HTML template
```

## Installation & Setup

### 1. Prerequisites
- Python 3.8 or higher
- Webcam
- GPU (optional, for faster training)

### 2. Clone and Setup Environment
```bash
# Clone the repository (if applicable)
cd asl_translator

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Mac/Linux:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Model Setup
Ensure you have the trained model in the `models/` directory:
```
models/
└── model_20251226_132123/
    ├── best_model.h5
    └── class_mapping.json
```

## Running the Application

### Method 1: Flask Web Application
```bash
python app.py
```
Then open your browser and go to: `http://localhost:5000`

### Method 2: Standalone Application (from test/app1.py)
```bash
python test/app1.py
```
This opens a desktop application window with the same functionality.

## Usage Guide

### 1. Start the Application
- Run the Flask app or standalone app
- Allow camera access when prompted
- Position your hand in front of the camera

### 2. Sign Recognition
- Show ASL signs to the camera
- The system will detect your hand and predict the corresponding letter
- Hold the sign steady for better accuracy
- The prediction appears in the main display

### 3. Building Sentences
- The system automatically builds sentences as you sign
- A pause of 1.2 seconds between signs adds the character to the sentence
- Use the "Space" button to add spaces between words
- Use the "Clear" button to reset the sentence

### 4. Word Suggestions
- As you sign, the system suggests words starting with your current buffer
- Click on any suggestion to add it to your sentence
- Suggestions include common ASL words and phrases

### 5. Text-to-Speech
- Click the "Speak" button to hear the translated sentence
- The system uses the default TTS engine on your system

## Features Explained

### Prediction Buffer
- The system uses a buffer of 15 predictions to ensure stability
- A sign is considered "stable" after 10 consistent predictions
- This reduces false positives and improves accuracy

### Confidence Threshold
- Default threshold: 70%
- Only predictions above this threshold are displayed
- Helps filter out low-confidence predictions

### Top Predictions
- Shows the top 3 predictions with confidence scores
- Helps understand model uncertainty
- Useful for debugging and training analysis

### Word Suggestions
- 60+ common ASL words and phrases
- Intelligent matching based on current buffer
- Clickable suggestions for quick sentence building

## API Endpoints

The Flask application provides the following endpoints:

- `GET /` - Main web interface
- `GET /video_feed` - Live video stream with processing
- `GET /state` - Current translator state (JSON)
- `GET /speak` - Trigger text-to-speech
- `GET /space` - Add space to sentence
- `GET /clear` - Clear sentence
- `GET /select/<word>` - Select suggested word

## Model Architecture

The system uses a hybrid CNN-LSTM architecture:

1. **CNN Layers**: Extract spatial features from hand landmarks
2. **LSTM Layers**: Model temporal dependencies in sequences
3. **Transformer Block**: Attention mechanism for better feature learning
4. **Output Layer**: Softmax classification for 26 ASL letters

## Training Your Own Model

If you want to train your own model:

### 1. Data Collection
```bash
python src/data_collection/collect_data.py --num_samples 200
```

### 2. Data Preprocessing
```bash
python src/preprocessing/preprocess_data.py
```

### 3. Model Training
```bash
python src/training/train_model.py
```

### 4. Model Evaluation
```bash
python src/evaluation/evaluate_model.py
```

## Troubleshooting

### Common Issues

1. **Camera not detected**
   - Ensure webcam is connected and not used by other applications
   - Check camera permissions

2. **Model loading errors**
   - Verify model files exist in the correct directory
   - Check model compatibility with TensorFlow version

3. **TTS not working**
   - TTS requires system-specific drivers
   - On Windows, ensure SAPI voices are installed

4. **Low accuracy**
   - Ensure good lighting conditions
   - Keep hand fully visible in camera frame
   - Hold signs steady for better recognition

### Performance Tips

1. **Lighting**: Use even, bright lighting without shadows
2. **Background**: Plain, contrasting background works best
3. **Hand Position**: Keep hand within camera frame, fully visible
4. **Sign Speed**: Hold signs steady for 1-2 seconds
5. **Distance**: Optimal distance is 2-3 feet from camera

## Technologies Used

- **Backend**: Flask (Python)
- **Computer Vision**: OpenCV, MediaPipe
- **Deep Learning**: TensorFlow, Keras
- **Frontend**: HTML5, CSS3, JavaScript, Bootstrap
- **Text-to-Speech**: pyttsx3
- **Model Architecture**: CNN-LSTM with Transformer

## Future Enhancements

1. **Multi-word Recognition**: Support for complete words and phrases
2. **More Sign Languages**: Support for BSL, ISL, etc.
3. **Mobile App**: React Native or Flutter application
4. **Cloud Deployment**: AWS/Azure deployment options
5. **User Profiles**: Personalized recognition models
6. **Offline Mode**: PWA capabilities for offline use

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## License

This project is for educational and research purposes. Please ensure you have appropriate licenses for all dependencies.

## Support

For issues and questions:
1. Check the troubleshooting section
2. Review the code comments
3. Create an issue with detailed description
4. Include system information and error logs

---

**Built with ❤️ for the ASL community**