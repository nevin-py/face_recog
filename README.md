# Face Recognition System

A comprehensive face recognition system that processes video data, trains lightweight models suitable for Raspberry Pi 4, and provides real-time inference capabilities.

## Features

- **Video Processing**: Extract frames from MP4 videos at configurable intervals
- **Face Detection**: Automatic face detection and annotation using face_recognition library
- **Interactive Review**: GUI-based frame classification system
- **Manual Annotation**: Tool for manual face annotation on problematic frames
- **Lightweight Training**: Train both SVM and Neural Network models optimized for Raspberry Pi 4
- **Real-time Inference**: Support for image, video, and live camera inference
- **TensorFlow Lite**: Optimized models for embedded devices

## System Requirements

### Training Environment (PC/Laptop)
- Python 3.8 or higher
- 4GB+ RAM (8GB+ recommended)
- GPU support optional (for CNN face detection)

### Inference Environment (Raspberry Pi 4)
- Raspberry Pi 4 (4GB+ RAM recommended)
- Python 3.8+
- Camera module (optional, for live inference)

## Installation

### 1. Clone/Setup the Project
```bash
cd G:/HOD
# Files are already in place
```

### 2. Install Dependencies
```bash
# Activate virtual environment
G:/HOD/.venv/Scripts/Activate.ps1

# Install required packages
pip install -r requirements.txt
```

**Note**: Installing dlib may take some time. If you encounter issues, try:
```bash
pip install cmake
pip install dlib
```

## Quick Start

### Full Pipeline (Recommended for First Use)
```bash
python main.py --mode full --video-folder "G:/HOD/videos" --person-name "YourName"
```

This will run the complete pipeline:
1. Extract frames from videos
2. Detect faces automatically
3. Open interactive review GUI
4. Train both SVM and Neural Network models
5. Save models for inference

### Step-by-Step Usage

#### 1. Extract Frames from Videos
```bash
python main.py --mode extract --video-folder "G:/HOD/videos" --person-name "YourName" --frame-interval 5
```

#### 2. Detect Faces in Frames
```bash
python main.py --mode detect --person-name "YourName"
```

#### 3. Review and Classify Frames
```bash
python main.py --mode review --person-name "YourName"
```

**Interactive Review Instructions:**
- Use arrow keys or buttons to navigate between frames
- Press 'G' or click "Good" for good quality faces
- Press 'B' or click "Bad" for poor quality faces
- Save progress with Ctrl+S or File menu
- Export results when done (File -> Export Results)

#### 4. Manual Annotation (Optional)
```bash
python main.py --mode annotate --person-name "YourName"
```

**Manual Annotation Instructions:**
- Load the bad_frames.json file from training_data folder
- Click and drag to draw bounding boxes around faces
- Navigate with arrow keys or buttons
- Save annotations when complete

#### 5. Train Models
```bash
python main.py --mode train --person-name "YourName"
```

This creates:
- `face_recognition_svm.pkl` - Fast SVM model
- `face_recognition_model.tflite` - Optimized TensorFlow Lite model
- `best_nn_model.h5` - Full Keras model
- `label_encoder.pkl` - Label encoder
- `model_info.json` - Model metadata

## Inference

### Process Single Image
```bash
python inference.py --mode image --input "path/to/image.jpg" --model-type svm
```

### Process Video File
```bash
python inference.py --mode video --input "path/to/video.mp4" --model-type svm --output "output_video.mp4"
```

### Live Camera Feed
```bash
python inference.py --mode camera --model-type svm --camera 0
```

### Advanced Inference Options
```bash
python inference.py --mode video --input "video.mp4" --model-type tflite --confidence 0.7
```

## Project Structure

```
face_recognition_workspace/
├── extracted_frames/           # Extracted video frames
│   └── [person_name]/         # Person-specific frames
├── annotated_frames/          # Face detection results
│   ├── detection_results.json # Detection metadata
│   └── training_data/         # Training data exports
│       ├── good_frames.json   # Good quality frames
│       ├── bad_frames.json    # Poor quality frames
│       └── manual_annotations.json # Manual annotations
└── models/                    # Trained models
    ├── face_recognition_svm.pkl
    ├── face_recognition_model.tflite
    ├── best_nn_model.h5
    ├── label_encoder.pkl
    ├── model_info.json
    └── training_history.png
```

## Configuration Options

### Video Processing
- `--frame-interval`: Extract every Nth frame (default: 5)
- Higher values = fewer frames but faster processing
- Lower values = more frames but slower processing

### Face Detection
- Model type: 'hog' (CPU, faster) vs 'cnn' (GPU, more accurate)
- Configurable in `face_detector.py`

### Model Training
- SVM: Fast training and inference, good for real-time applications
- Neural Network: More accurate, optimized for Raspberry Pi
- TensorFlow Lite: Most efficient for embedded devices

### Inference
- `--confidence`: Recognition confidence threshold (0.0-1.0)
- `--model-type`: Choose between 'svm' or 'tflite'
- `--camera`: Camera device index for live inference

## Raspberry Pi 4 Deployment

### 1. Copy Models to Pi
```bash
scp -r face_recognition_workspace/models pi@your-pi-ip:/home/pi/face_recognition/
```

### 2. Install Dependencies on Pi
```bash
# On Raspberry Pi
pip install opencv-python face-recognition tensorflow-lite-runtime numpy
```

### 3. Run Inference
```bash
# On Raspberry Pi
python inference.py --mode camera --model-type tflite --model-dir /home/pi/face_recognition/models
```

## Performance Tips

### Training Performance
- Use 'hog' face detection model for faster processing
- Reduce frame interval to extract fewer frames
- Use GPU if available ('cnn' model)

### Inference Performance
- Use TensorFlow Lite models for best performance on Pi
- Process every few frames for real-time video (configurable in inference.py)
- Reduce image resolution if needed

### Raspberry Pi Optimization
- Use TensorFlow Lite models
- Enable GPU acceleration if available
- Adjust processing frequency based on performance needs

## Troubleshooting

### Common Issues

1. **dlib installation fails**
   ```bash
   pip install cmake
   pip install dlib --no-cache-dir
   ```

2. **Out of memory during training**
   - Reduce the number of training frames
   - Use fewer epochs for neural network training

3. **Slow inference on Raspberry Pi**
   - Use TensorFlow Lite models
   - Process fewer frames per second
   - Reduce input image resolution

4. **Poor recognition accuracy**
   - Increase training data quality
   - Manually annotate more bad frames
   - Adjust confidence threshold
   - Use neural network model instead of SVM

### Performance Benchmarks

**Training (typical PC):**
- Frame extraction: ~10-50 frames/second
- Face detection: ~5-20 frames/second
- Model training: 1-10 minutes

**Inference (Raspberry Pi 4):**
- SVM model: ~5-10 FPS
- TensorFlow Lite: ~3-8 FPS
- Live camera: ~2-5 FPS

## Advanced Usage

### Custom Model Parameters
Edit the respective class files to modify:
- Face detection thresholds
- Model architectures
- Training parameters
- Inference settings

### Batch Processing
Process multiple video folders:
```bash
for folder in folder1 folder2 folder3; do
    python main.py --mode full --video-folder "$folder" --person-name "$(basename $folder)"
done
```

### Integration with Other Systems
The inference engine can be imported and used in other Python applications:

```python
from inference import FaceRecognitionInference

# Initialize
inference = FaceRecognitionInference("models/")
inference.load_tflite_model()

# Process image
result = inference.process_image("image.jpg")
print(f"Is target person: {result['faces'][0]['is_target_person']}")
```

## License

This project is provided as-is for educational and research purposes.

## Support

For issues and questions, check the pipeline logs in `face_recognition_workspace/pipeline.log` for detailed error information.
