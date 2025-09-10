#!/usr/bin/env python3
"""
Face Recognition System - Main Orchestrator

This script coordinates the entire face recognition pipeline:
1. Extract frames from videos
2. Detect and annotate faces
3. Review frames interactively
4. Manual annotation of bad frames
5. Train lightweight models
6. Run inference on new data

Usage:
    python main.py --help
"""

import argparse
import sys
import json
import logging
from pathlib import Path
import subprocess

from video_processor import VideoProcessor
from face_detector import FaceDetector
from frame_reviewer import FrameReviewer
from manual_annotator import ManualAnnotator
from model_trainer import LightweightFaceRecognitionTrainer
from inference import FaceRecognitionInference

class FaceRecognitionPipeline:
    """Main pipeline orchestrator for face recognition system."""
    
    def __init__(self, work_dir="face_recognition_workspace"):
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(exist_ok=True)
        
        # Setup logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(self.work_dir / 'pipeline.log'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
        
        self.logger.info(f"Face Recognition Pipeline initialized in {self.work_dir}")
    
    def extract_frames(self, video_folder, person_name, frame_interval=5, max_frames_per_video=None):
        """Step 1: Extract frames from videos."""
        self.logger.info("=" * 50)
        self.logger.info("STEP 1: EXTRACTING FRAMES FROM VIDEOS")
        self.logger.info("=" * 50)
        
        # Create processor
        processor = VideoProcessor(str(self.work_dir / "extracted_frames"))
        
        # Process videos
        frame_paths = processor.process_video_folder(
            video_folder, 
            person_name, 
            frame_interval, 
            max_frames_per_video
        )
        
        if not frame_paths:
            self.logger.error("No frames extracted. Check video folder path and format.")
            return False
        
        self.logger.info(f"Successfully extracted {len(frame_paths)} frames")
        return frame_paths
    
    def detect_faces(self, frame_paths=None, person_name=None):
        """Step 2: Detect and annotate faces in frames."""
        self.logger.info("=" * 50)
        self.logger.info("STEP 2: DETECTING AND ANNOTATING FACES")
        self.logger.info("=" * 50)
        
        # Find frame paths if not provided
        if frame_paths is None:
            frames_dir = self.work_dir / "extracted_frames"
            if person_name:
                frames_dir = frames_dir / person_name
            
            frame_paths = []
            for ext in ['.jpg', '.jpeg', '.png']:
                frame_paths.extend(list(frames_dir.glob(f"*{ext}")))
            frame_paths = [str(p) for p in frame_paths]
        
        if not frame_paths:
            self.logger.error("No frames found for face detection.")
            return False
        
        # Create detector
        detector = FaceDetector(model='hog')  # Use 'cnn' for better accuracy with GPU
        
        # Process frames
        results = detector.process_frame_batch(
            frame_paths, 
            str(self.work_dir / "annotated_frames")
        )
        
        self.logger.info(f"Face detection complete:")
        self.logger.info(f"  - Processed frames: {results['total_frames']}")
        self.logger.info(f"  - Frames with faces: {results['frames_with_faces']}")
        self.logger.info(f"  - Total faces detected: {results['total_faces']}")
        
        return results
    
    def review_frames(self, detection_results_path=None):
        """Step 3: Interactive frame review."""
        self.logger.info("=" * 50)
        self.logger.info("STEP 3: INTERACTIVE FRAME REVIEW")
        self.logger.info("=" * 50)
        
        # Find detection results if not provided
        if detection_results_path is None:
            detection_results_path = self.work_dir / "annotated_frames" / "detection_results.json"
        
        if not Path(detection_results_path).exists():
            self.logger.error(f"Detection results not found: {detection_results_path}")
            return False
        
        self.logger.info("Starting interactive frame review...")
        self.logger.info("Instructions:")
        self.logger.info("  - Use arrow keys or buttons to navigate")
        self.logger.info("  - Press 'G' or click 'Good' for good frames")
        self.logger.info("  - Press 'B' or click 'Bad' for bad frames")
        self.logger.info("  - Save your work regularly (Ctrl+S)")
        
        try:
            reviewer = FrameReviewer(str(detection_results_path))
            reviewer.run()
            return True
        except Exception as e:
            self.logger.error(f"Error in frame review: {e}")
            return False
    
    def manual_annotation(self):
        """Step 4: Manual annotation of bad frames."""
        self.logger.info("=" * 50)
        self.logger.info("STEP 4: MANUAL ANNOTATION OF BAD FRAMES")
        self.logger.info("=" * 50)
        
        self.logger.info("Starting manual annotation tool...")
        self.logger.info("Instructions:")
        self.logger.info("  - Load the bad_frames.json file")
        self.logger.info("  - Click and drag to draw bounding boxes around faces")
        self.logger.info("  - Use navigation buttons or arrow keys to move between frames")
        self.logger.info("  - Save annotations when complete")
        
        try:
            annotator = ManualAnnotator()
            annotator.run()
            return True
        except Exception as e:
            self.logger.error(f"Error in manual annotation: {e}")
            return False
    
    def train_models(self, person_name):
        """Step 5: Train face recognition models."""
        self.logger.info("=" * 50)
        self.logger.info("STEP 5: TRAINING FACE RECOGNITION MODELS")
        self.logger.info("=" * 50)
        
        # Find training data files
        training_dir = self.work_dir / "training_data"
        good_frames_path = training_dir / "good_frames.json"
        manual_annotations_path = training_dir / "manual_annotations.json"
        
        if not good_frames_path.exists():
            self.logger.error(f"Good frames data not found: {good_frames_path}")
            self.logger.error("Please complete frame review first.")
            return False
        
        # Create trainer
        model_dir = self.work_dir / "models"
        trainer = LightweightFaceRecognitionTrainer(str(model_dir))
        
        try:
            # Load training data
            trainer.load_training_data(
                str(good_frames_path),
                str(manual_annotations_path) if manual_annotations_path.exists() else None,
                person_name
            )
            
            # Train SVM model (faster, good for Raspberry Pi)
            self.logger.info("Training SVM model...")
            svm_model = trainer.train_svm_model()
            
            # Train neural network model (more accurate)
            self.logger.info("Training neural network model...")
            nn_model, history = trainer.train_neural_network(epochs=50)
            
            # Create model info
            trainer.create_model_info(person_name)
            
            self.logger.info("Model training complete!")
            self.logger.info(f"Models saved to: {model_dir}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error in model training: {e}")
            return False
    
    def run_inference(self, mode, input_path=None, model_type='svm'):
        """Step 6: Run inference on new data."""
        self.logger.info("=" * 50)
        self.logger.info("STEP 6: RUNNING INFERENCE")
        self.logger.info("=" * 50)
        
        model_dir = self.work_dir / "models"
        if not model_dir.exists():
            self.logger.error("No trained models found. Please train models first.")
            return False
        
        try:
            inference = FaceRecognitionInference(str(model_dir))
            
            if mode == 'image':
                if not input_path:
                    self.logger.error("Input path required for image mode.")
                    return False
                
                results = inference.process_image(input_path, model_type)
                self.logger.info(f"Image processing results:")
                self.logger.info(json.dumps(results, indent=2))
            
            elif mode == 'video':
                if not input_path:
                    self.logger.error("Input path required for video mode.")
                    return False
                
                output_path = str(Path(input_path).parent / f"{Path(input_path).stem}_recognized.mp4")
                results = inference.process_video(input_path, model_type, output_path)
                self.logger.info(f"Video processing results:")
                self.logger.info(json.dumps(results, indent=2))
            
            elif mode == 'camera':
                self.logger.info("Starting live camera inference. Press 'q' to quit.")
                inference.process_camera(model_type)
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error in inference: {e}")
            return False
    
    def run_full_pipeline(self, video_folder, person_name, frame_interval=5):
        """Run the complete pipeline from start to finish."""
        self.logger.info("=" * 60)
        self.logger.info("STARTING FULL FACE RECOGNITION PIPELINE")
        self.logger.info("=" * 60)
        
        # Step 1: Extract frames
        frame_paths = self.extract_frames(video_folder, person_name, frame_interval)
        if not frame_paths:
            return False
        
        # Step 2: Detect faces
        detection_results = self.detect_faces(frame_paths, person_name)
        if not detection_results:
            return False
        
        # Step 3: Interactive review (manual step)
        self.logger.info("\\n" + "=" * 60)
        self.logger.info("MANUAL STEP: FRAME REVIEW")
        self.logger.info("=" * 60)
        self.logger.info("The frame review GUI will open.")
        self.logger.info("Please classify frames as 'good' or 'bad'.")
        self.logger.info("Export the results when done, then close the window.")
        
        success = self.review_frames()
        if not success:
            return False
        
        # Check if good frames data was exported
        good_frames_path = self.work_dir / "training_data" / "good_frames.json"
        if not good_frames_path.exists():
            self.logger.error("Good frames data not found. Please export results from frame review.")
            return False
        
        # Step 4: Manual annotation (optional)
        bad_frames_path = self.work_dir / "training_data" / "bad_frames.json"
        if bad_frames_path.exists():
            self.logger.info("\\n" + "=" * 60)
            self.logger.info("OPTIONAL STEP: MANUAL ANNOTATION")
            self.logger.info("=" * 60)
            self.logger.info("Bad frames detected. You can manually annotate them.")
            self.logger.info("This step is optional but can improve model performance.")
            
            response = input("Do you want to manually annotate bad frames? (y/n): ")
            if response.lower() == 'y':
                self.manual_annotation()
        
        # Step 5: Train models
        success = self.train_models(person_name)
        if not success:
            return False
        
        self.logger.info("\\n" + "=" * 60)
        self.logger.info("PIPELINE COMPLETE!")
        self.logger.info("=" * 60)
        self.logger.info("Your face recognition system is ready!")
        self.logger.info(f"Models saved to: {self.work_dir / 'models'}")
        self.logger.info("You can now use the inference script to recognize faces.")
        
        return True

def main():
    parser = argparse.ArgumentParser(description='Face Recognition System Pipeline')
    
    # Pipeline mode
    parser.add_argument('--mode', type=str, 
                       choices=['full', 'extract', 'detect', 'review', 'annotate', 'train', 'inference'],
                       required=True, help='Pipeline mode to run')
    
    # Common arguments
    parser.add_argument('--work-dir', type=str, default='face_recognition_workspace',
                       help='Working directory for the pipeline')
    parser.add_argument('--person-name', type=str, required=True,
                       help='Name of the person to recognize')
    
    # Video processing arguments
    parser.add_argument('--video-folder', type=str,
                       help='Folder containing training videos')
    parser.add_argument('--frame-interval', type=int, default=5,
                       help='Extract every Nth frame from videos')
    
    # Inference arguments
    parser.add_argument('--inference-mode', type=str, choices=['image', 'video', 'camera'],
                       help='Inference mode (for inference step)')
    parser.add_argument('--input', type=str,
                       help='Input file path (for inference)')
    parser.add_argument('--model-type', type=str, choices=['svm', 'tflite'], default='svm',
                       help='Model type for inference')
    
    args = parser.parse_args()
    
    # Create pipeline
    pipeline = FaceRecognitionPipeline(args.work_dir)
    
    try:
        if args.mode == 'full':
            if not args.video_folder:
                print("Error: --video-folder required for full pipeline mode")
                sys.exit(1)
            
            success = pipeline.run_full_pipeline(args.video_folder, args.person_name, args.frame_interval)
            sys.exit(0 if success else 1)
        
        elif args.mode == 'extract':
            if not args.video_folder:
                print("Error: --video-folder required for extract mode")
                sys.exit(1)
            
            frame_paths = pipeline.extract_frames(args.video_folder, args.person_name, args.frame_interval)
            sys.exit(0 if frame_paths else 1)
        
        elif args.mode == 'detect':
            detection_results = pipeline.detect_faces(person_name=args.person_name)
            sys.exit(0 if detection_results else 1)
        
        elif args.mode == 'review':
            success = pipeline.review_frames()
            sys.exit(0 if success else 1)
        
        elif args.mode == 'annotate':
            success = pipeline.manual_annotation()
            sys.exit(0 if success else 1)
        
        elif args.mode == 'train':
            success = pipeline.train_models(args.person_name)
            sys.exit(0 if success else 1)
        
        elif args.mode == 'inference':
            if not args.inference_mode:
                print("Error: --inference-mode required for inference mode")
                sys.exit(1)
            
            success = pipeline.run_inference(args.inference_mode, args.input, args.model_type)
            sys.exit(0 if success else 1)
    
    except KeyboardInterrupt:
        print("\\nPipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"Pipeline error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
