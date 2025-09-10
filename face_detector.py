import cv2
import face_recognition
import numpy as np
from pathlib import Path
import json
import logging
from typing import List, Dict, Tuple

class FaceDetector:
    """Handles face detection and annotation in images."""
    
    def __init__(self, model='hog'):
        """
        Initialize face detector.
        
        Args:
            model (str): 'hog' for CPU (faster), 'cnn' for GPU (more accurate)
        """
        self.model = model
        self.logger = logging.getLogger(__name__)
        
    def detect_faces(self, image_path):
        """
        Detect faces in an image.
        
        Args:
            image_path (str): Path to image file
            
        Returns:
            dict: Detection results with face locations and encodings
        """
        try:
            # Load image
            image = face_recognition.load_image_file(image_path)
            
            # Find face locations
            face_locations = face_recognition.face_locations(image, model=self.model)
            
            # Get face encodings
            face_encodings = face_recognition.face_encodings(image, face_locations)
            
            return {
                'image_path': str(image_path),
                'face_locations': face_locations,
                'face_encodings': [encoding.tolist() for encoding in face_encodings],
                'num_faces': len(face_locations)
            }
            
        except Exception as e:
            self.logger.error(f"Error processing {image_path}: {str(e)}")
            return {
                'image_path': str(image_path),
                'face_locations': [],
                'face_encodings': [],
                'num_faces': 0,
                'error': str(e)
            }
    
    def annotate_image(self, image_path, face_locations, output_path=None):
        """
        Draw bounding boxes around detected faces.
        
        Args:
            image_path (str): Path to input image
            face_locations (list): List of face locations
            output_path (str): Path to save annotated image
            
        Returns:
            numpy.ndarray: Annotated image
        """
        # Load image with OpenCV
        image = cv2.imread(image_path)
        
        if image is None:
            self.logger.error(f"Could not load image: {image_path}")
            return None
        
        # Draw rectangles around faces
        for (top, right, bottom, left) in face_locations:
            # Draw rectangle
            cv2.rectangle(image, (left, top), (right, bottom), (0, 255, 0), 2)
            
            # Add face number
            cv2.putText(image, f"Face", (left, top - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # Save annotated image if output path provided
        if output_path:
            cv2.imwrite(output_path, image)
        
        return image
    
    def process_frame_batch(self, frame_paths, output_dir="annotated_frames"):
        """
        Process multiple frames and detect faces.
        
        Args:
            frame_paths (list): List of frame file paths
            output_dir (str): Directory to save results
            
        Returns:
            dict: Complete detection results
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)
        
        results = {
            'total_frames': len(frame_paths),
            'frames_with_faces': 0,
            'total_faces': 0,
            'detection_results': []
        }
        
        self.logger.info(f"Processing {len(frame_paths)} frames...")
        
        for i, frame_path in enumerate(frame_paths):
            self.logger.info(f"Processing frame {i+1}/{len(frame_paths)}: {Path(frame_path).name}")
            
            # Detect faces
            detection_result = self.detect_faces(frame_path)
            
            if detection_result['num_faces'] > 0:
                results['frames_with_faces'] += 1
                results['total_faces'] += detection_result['num_faces']
                
                # Create annotated image
                frame_name = Path(frame_path).stem
                annotated_path = output_dir / f"{frame_name}_annotated.jpg"
                
                self.annotate_image(
                    frame_path, 
                    detection_result['face_locations'], 
                    str(annotated_path)
                )
                
                detection_result['annotated_path'] = str(annotated_path)
            
            results['detection_results'].append(detection_result)
        
        # Save results to JSON
        results_file = output_dir / "detection_results.json"
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        self.logger.info(f"Detection complete:")
        self.logger.info(f"  - Total frames: {results['total_frames']}")
        self.logger.info(f"  - Frames with faces: {results['frames_with_faces']}")
        self.logger.info(f"  - Total faces detected: {results['total_faces']}")
        
        return results
    
    def filter_good_faces(self, detection_results, min_face_size=50, max_faces_per_frame=3):
        """
        Filter detection results to identify good quality faces.
        
        Args:
            detection_results (dict): Results from process_frame_batch
            min_face_size (int): Minimum face size in pixels
            max_faces_per_frame (int): Maximum faces per frame to consider
            
        Returns:
            dict: Filtered results with quality scores
        """
        good_frames = []
        
        for result in detection_results['detection_results']:
            if result['num_faces'] == 0:
                continue
            
            frame_quality = self._assess_frame_quality(result, min_face_size)
            
            if (frame_quality['is_good'] and 
                result['num_faces'] <= max_faces_per_frame):
                good_frames.append({
                    'image_path': result['image_path'],
                    'annotated_path': result.get('annotated_path'),
                    'face_locations': result['face_locations'],
                    'face_encodings': result['face_encodings'],
                    'quality_score': frame_quality['quality_score'],
                    'num_faces': result['num_faces']
                })
        
        return {
            'total_good_frames': len(good_frames),
            'good_frames': good_frames
        }
    
    def _assess_frame_quality(self, detection_result, min_face_size):
        """Assess the quality of faces in a frame."""
        if detection_result['num_faces'] == 0:
            return {'is_good': False, 'quality_score': 0}
        
        quality_scores = []
        
        for (top, right, bottom, left) in detection_result['face_locations']:
            face_width = right - left
            face_height = bottom - top
            face_size = min(face_width, face_height)
            
            # Size score (0-1)
            size_score = min(1.0, face_size / (min_face_size * 2))
            
            # Aspect ratio score (closer to 1 is better)
            aspect_ratio = face_width / face_height
            aspect_score = 1.0 - abs(1.0 - aspect_ratio)
            
            # Overall quality score
            quality_score = (size_score * 0.7) + (aspect_score * 0.3)
            quality_scores.append(quality_score)
        
        avg_quality = sum(quality_scores) / len(quality_scores)
        
        return {
            'is_good': avg_quality > 0.5 and all(score > 0.3 for score in quality_scores),
            'quality_score': avg_quality
        }

if __name__ == "__main__":
    # Example usage
    detector = FaceDetector(model='hog')  # Use 'cnn' for better accuracy with GPU
    
    # Test on a single image
    # result = detector.detect_faces("path/to/image.jpg")
    # print(f"Found {result['num_faces']} faces")
    
    print("Face detector ready!")
