#!/usr/bin/env python3
"""
Export Training Data Script

This script exports the frame classifications to the format needed for model training.
"""

import os
import json
import sys
from pathlib import Path

def export_training_data(person_name, workspace_root="G:/HOD"):
    """Export frame classifications to training data format"""
    
    workspace_path = Path(workspace_root) / "face_recognition_workspace"
    annotated_frames_dir = workspace_path / "annotated_frames"
    training_data_dir = workspace_path / "training_data"
    
    # Create training data directory if it doesn't exist
    training_data_dir.mkdir(parents=True, exist_ok=True)
    
    # Load frame classifications
    classifications_file = annotated_frames_dir / "frame_classifications.json"
    if not classifications_file.exists():
        print(f"Error: Classifications file not found at {classifications_file}")
        return False
    
    with open(classifications_file, 'r') as f:
        data = json.load(f)
    
    classifications = data.get('classifications', {})
    if not classifications:
        print("No classifications found!")
        return False
    
    # Load detection results
    detection_results_file = annotated_frames_dir / "detection_results.json"
    if not detection_results_file.exists():
        print(f"Error: Detection results file not found at {detection_results_file}")
        return False
    
    with open(detection_results_file, 'r') as f:
        detection_data = json.load(f)
    
    # Build a lookup dictionary from detection results
    detection_lookup = {}
    for result in detection_data.get("detection_results", []):
        image_path = result.get("image_path", "")
        detection_lookup[image_path] = result
    
    # Create good_frames.json for training
    good_frames = {}
    bad_frames = {}
    
    for frame_path, classification in classifications.items():
        # Find the corresponding detection results
        matching_detection = detection_lookup.get(frame_path)
        
        if matching_detection is None:
            print(f"Warning: No detection data found for {Path(frame_path).name}")
            continue
        
        # Convert face_locations to the format expected by training
        faces = []
        face_locations = matching_detection.get("face_locations", [])
        face_encodings = matching_detection.get("face_encodings", [])
        
        for i, face_loc in enumerate(face_locations):
            face_entry = {
                "location": face_loc,
                "encoding": face_encodings[i] if i < len(face_encodings) else None
            }
            faces.append(face_entry)
        
        # Create the entry for training data
        training_entry = {
            "faces": faces,
            "classification": classification,
            "frame_path": frame_path
        }
        
        if classification == "good":
            good_frames[frame_path] = training_entry
        elif classification == "bad":
            bad_frames[frame_path] = training_entry
    
    # Export good frames
    good_frames_file = training_data_dir / "good_frames.json"
    with open(good_frames_file, 'w') as f:
        json.dump(good_frames, f, indent=2)
    
    # Export bad frames
    bad_frames_file = training_data_dir / "bad_frames.json"
    with open(bad_frames_file, 'w') as f:
        json.dump(bad_frames, f, indent=2)
    
    print(f"\nTraining data exported successfully!")
    print(f"Good frames: {len(good_frames)} ({good_frames_file})")
    print(f"Bad frames: {len(bad_frames)} ({bad_frames_file})")
    print(f"Total classified: {len(good_frames) + len(bad_frames)}")
    
    return True

if __name__ == "__main__":
    person_name = sys.argv[1] if len(sys.argv) > 1 else "Person1"
    success = export_training_data(person_name)
    sys.exit(0 if success else 1)
