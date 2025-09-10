import cv2
import numpy as np
import pickle
import json
import numpy as np

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        elif isinstance(obj, np.bool_):
            return bool(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return json.JSONEncoder.default(self, obj)
import face_recognition
import argparse
import time
from pathlib import Path
import logging
import tensorflow as tf

class FaceRecognitionInference:
    """Inference engine for face recognition on Raspberry Pi 4."""
    
    def __init__(self, model_dir="models"):
        self.model_dir = Path(model_dir)
        self.model = None
        self.label_encoder = None
        self.model_type = None
        self.person_name = None
        self.confidence_threshold = 0.6
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        # Load model info
        self._load_model_info()
    
    def _load_model_info(self):
        """Load model information."""
        info_path = self.model_dir / "model_info.json"
        
        if info_path.exists():
            with open(info_path, 'r') as f:
                info = json.load(f)
                self.person_name = info.get('person_name', 'Unknown')
                self.logger.info(f"Loaded model info for: {self.person_name}")
    
    def load_svm_model(self):
        """Load SVM model."""
        model_path = self.model_dir / "face_recognition_svm.pkl"
        
        if not model_path.exists():
            raise FileNotFoundError(f"SVM model not found: {model_path}")
        
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
            self.model = model_data['model']
            self.label_encoder = model_data['label_encoder']
            self.model_type = 'svm'
        
        self.logger.info("SVM model loaded successfully")
    
    def load_tflite_model(self):
        """Load TensorFlow Lite model."""
        model_path = self.model_dir / "face_recognition_model.tflite"
        label_path = self.model_dir / "label_encoder.pkl"
        
        if not model_path.exists():
            raise FileNotFoundError(f"TFLite model not found: {model_path}")
        
        if not label_path.exists():
            raise FileNotFoundError(f"Label encoder not found: {label_path}")
        
        # Load TFLite model
        self.interpreter = tf.lite.Interpreter(model_path=str(model_path))
        self.interpreter.allocate_tensors()
        
        # Get input and output details
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        
        # Load label encoder
        with open(label_path, 'rb') as f:
            self.label_encoder = pickle.load(f)
        
        self.model_type = 'tflite'
        self.logger.info("TensorFlow Lite model loaded successfully")
    
    def predict_face(self, face_encoding):
        """
        Predict the identity of a face.
        
        Args:
            face_encoding: 128-dimensional face encoding
            
        Returns:
            dict: Prediction results
        """
        if self.model is None and not hasattr(self, 'interpreter'):
            raise ValueError("No model loaded. Call load_svm_model() or load_tflite_model() first.")
        
        face_encoding = np.array(face_encoding).reshape(1, -1)
        
        if self.model_type == 'svm':
            # SVM prediction
            prediction = self.model.predict(face_encoding)[0]
            probabilities = self.model.predict_proba(face_encoding)[0]
            confidence = np.max(probabilities)
            
            predicted_name = self.label_encoder.inverse_transform([prediction])[0]
            
        elif self.model_type == 'tflite':
            # TensorFlow Lite prediction
            self.interpreter.set_tensor(self.input_details[0]['index'], face_encoding.astype(np.float32))
            self.interpreter.invoke()
            
            output_data = self.interpreter.get_tensor(self.output_details[0]['index'])
            probabilities = output_data[0]
            
            prediction = np.argmax(probabilities)
            confidence = np.max(probabilities)
            
            predicted_name = self.label_encoder.inverse_transform([prediction])[0]
        
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        # Determine final result
        is_target_person = (predicted_name == self.person_name and 
                           confidence >= self.confidence_threshold)
        
        return {
            'predicted_name': predicted_name,
            'confidence': float(confidence),
            'is_target_person': is_target_person,
            'probabilities': probabilities.tolist() if hasattr(probabilities, 'tolist') else list(probabilities)
        }
    
    def process_image(self, image_path, model_type='svm'):
        """
        Process a single image for face recognition.
        
        Args:
            image_path: Path to the image file
            model_type: 'svm' or 'tflite'
            
        Returns:
            dict: Detection and recognition results
        """
        # Load appropriate model
        if model_type == 'svm' and self.model_type != 'svm':
            self.load_svm_model()
        elif model_type == 'tflite' and self.model_type != 'tflite':
            self.load_tflite_model()
        
        # Load and process image
        image = face_recognition.load_image_file(image_path)
        rgb_image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        # Detect faces
        face_locations = face_recognition.face_locations(image)
        face_encodings = face_recognition.face_encodings(image, face_locations)
        
        results = {
            'image_path': str(image_path),
            'num_faces': len(face_locations),
            'faces': []
        }
        
        # Process each face
        for i, (face_encoding, face_location) in enumerate(zip(face_encodings, face_locations)):
            # Predict identity
            prediction = self.predict_face(face_encoding)
            
            # Add face location info
            top, right, bottom, left = face_location
            prediction.update({
                'face_id': i,
                'location': {
                    'top': top,
                    'right': right,
                    'bottom': bottom,
                    'left': left
                }
            })
            
            results['faces'].append(prediction)
            
            # Draw bounding box and label on image
            color = (0, 255, 0) if prediction['is_target_person'] else (0, 0, 255)
            cv2.rectangle(rgb_image, (left, top), (right, bottom), color, 2)
            
            # Display HOD or NOT HOD instead of name
            if prediction['is_target_person']:
                display_text = "HOD"
            else:
                display_text = "NOT HOD"
                
            label = f"{display_text} ({prediction['confidence']:.2f})"
            cv2.putText(rgb_image, label, (left, top - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # Save annotated image
        output_path = Path(image_path).parent / f"{Path(image_path).stem}_recognized.jpg"
        cv2.imwrite(str(output_path), rgb_image)
        results['annotated_image_path'] = str(output_path)
        
        return results
    
    def process_video(self, video_path, model_type='svm', output_path=None):
        """
        Process a video file for face recognition.
        
        Args:
            video_path: Path to the video file
            model_type: 'svm' or 'tflite'
            output_path: Path to save output video
            
        Returns:
            dict: Overall results
        """
        # Load appropriate model
        if model_type == 'svm' and self.model_type != 'svm':
            self.load_svm_model()
        elif model_type == 'tflite' and self.model_type != 'tflite':
            self.load_tflite_model()
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Setup output video writer if path provided
        out = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Process video
        frame_results = []
        target_person_frames = 0
        frame_count = 0
        
        self.logger.info(f"Processing video: {video_path}")
        self.logger.info(f"Total frames: {total_frames}")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convert BGR to RGB for face_recognition
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Detect faces (process every 5th frame for performance)
            if frame_count % 5 == 0:
                face_locations = face_recognition.face_locations(rgb_frame)
                face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
                
                frame_has_target = False
                
                for face_encoding, face_location in zip(face_encodings, face_locations):
                    # Predict identity
                    prediction = self.predict_face(face_encoding)
                    
                    if prediction['is_target_person']:
                        frame_has_target = True
                    
                    # Draw on frame
                    top, right, bottom, left = face_location
                    color = (0, 255, 0) if prediction['is_target_person'] else (0, 0, 255)
                    cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                    
                    # Display HOD or NOT HOD instead of name
                    if prediction['is_target_person']:
                        display_text = "HOD"
                    else:
                        display_text = "NOT HOD"
                        
                    label = f"{display_text} ({prediction['confidence']:.2f})"
                    cv2.putText(frame, label, (left, top - 10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                
                if frame_has_target:
                    target_person_frames += 1
                
                frame_results.append({
                    'frame_number': frame_count,
                    'has_target_person': frame_has_target,
                    'num_faces': len(face_locations)
                })
            
            # Write frame to output video
            if out:
                out.write(frame)
            
            frame_count += 1
            
            # Progress update
            if frame_count % 100 == 0:
                progress = (frame_count / total_frames) * 100
                self.logger.info(f"Progress: {progress:.1f}% ({frame_count}/{total_frames})")
        
        # Cleanup
        cap.release()
        if out:
            out.release()
        
        results = {
            'video_path': str(video_path),
            'total_frames': frame_count,
            'target_person_frames': target_person_frames,
            'target_person_percentage': (target_person_frames / frame_count) * 100,
            'output_video_path': output_path,
            'frame_results': frame_results
        }
        
        self.logger.info(f"Video processing complete:")
        self.logger.info(f"  - Target person found in {target_person_frames}/{frame_count} frames")
        self.logger.info(f"  - Percentage: {results['target_person_percentage']:.2f}%")
        
        return results
    
    def process_camera(self, model_type='svm', camera_index=0):
        """
        Process live camera feed for face recognition.
        
        Args:
            model_type: 'svm' or 'tflite'
            camera_index: Camera device index
        """
        # Load appropriate model
        if model_type == 'svm' and self.model_type != 'svm':
            self.load_svm_model()
        elif model_type == 'tflite' and self.model_type != 'tflite':
            self.load_tflite_model()
        
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise ValueError(f"Could not open camera: {camera_index}")
        
        self.logger.info("Starting live camera feed. Press 'q' to quit.")
        
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process every 3rd frame for performance
            if frame_count % 3 == 0:
                # Convert BGR to RGB
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Detect faces
                face_locations = face_recognition.face_locations(rgb_frame)
                face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
                
                # Process each face
                for face_encoding, face_location in zip(face_encodings, face_locations):
                    # Predict identity
                    prediction = self.predict_face(face_encoding)
                    
                    # Draw bounding box and label
                    top, right, bottom, left = face_location
                    color = (0, 255, 0) if prediction['is_target_person'] else (0, 0, 255)
                    cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                    
                    # Display HOD or NOT HOD instead of name
                    if prediction['is_target_person']:
                        display_text = "HOD"
                        status_color = (0, 255, 0)  # Green
                    else:
                        display_text = "NOT HOD"
                        status_color = (0, 0, 255)  # Red
                    
                    label = f"{display_text} ({prediction['confidence']:.2f})"
                    cv2.putText(frame, label, (left, top - 10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
                    
                    # Display large status text
                    cv2.putText(frame, display_text, (10, 50), 
                               cv2.FONT_HERSHEY_SIMPLEX, 2, status_color, 3)
            
            # Display frame
            cv2.imshow('Face Recognition', frame)
            
            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            
            frame_count += 1
        
        cap.release()
        cv2.destroyAllWindows()

def main():
    parser = argparse.ArgumentParser(description='Face Recognition Inference')
    parser.add_argument('--model-dir', type=str, default='models', 
                       help='Directory containing the trained models')
    parser.add_argument('--model-type', type=str, choices=['svm', 'tflite'], 
                       default='svm', help='Model type to use')
    parser.add_argument('--mode', type=str, choices=['image', 'video', 'camera'], 
                       required=True, help='Processing mode')
    parser.add_argument('--input', type=str, help='Input file path (for image/video mode)')
    parser.add_argument('--output', type=str, help='Output file path (optional)')
    parser.add_argument('--camera', type=int, default=0, help='Camera index for camera mode')
    parser.add_argument('--confidence', type=float, default=0.6, 
                       help='Confidence threshold for recognition')
    
    args = parser.parse_args()
    
    # Initialize inference engine
    inference = FaceRecognitionInference(args.model_dir)
    inference.confidence_threshold = args.confidence
    
    try:
        if args.mode == 'image':
            if not args.input:
                print("Error: --input required for image mode")
                return
            
            results = inference.process_image(args.input, args.model_type)
            print(f"Results: {json.dumps(results, indent=2, cls=NumpyEncoder)}")
        
        elif args.mode == 'video':
            if not args.input:
                print("Error: --input required for video mode")
                return
            
            results = inference.process_video(args.input, args.model_type, args.output)
            print(f"Results: {json.dumps(results, indent=2, cls=NumpyEncoder)}")
        
        elif args.mode == 'camera':
            inference.process_camera(args.model_type, args.camera)
    
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()

# .\.venv\Scripts\python.exe inference.py --mode camera --model-dir "G:\HOD\face_recognition_workspace\models" --model-type svm --camera 0