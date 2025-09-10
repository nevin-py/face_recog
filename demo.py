#!/usr/bin/env python3
"""
Demo script to test the face recognition system with existing videos.
This script will run a quick test of the pipeline using your video files.
"""

import os
import sys
from pathlib import Path
import logging

# Add current directory to path to import our modules
sys.path.append(str(Path(__file__).parent))

from main import FaceRecognitionPipeline

def demo():
    """Run a demonstration of the face recognition system."""
    print("=" * 60)
    print("FACE RECOGNITION SYSTEM DEMO")
    print("=" * 60)
    
    # Setup paths
    video_folder = Path("G:/HOD/videos")
    work_dir = Path("G:/HOD/demo_workspace")
    person_name = "demo_person"
    
    # Check if videos exist
    if not video_folder.exists():
        print(f"Error: Video folder not found: {video_folder}")
        return False
    
    # List available videos
    video_files = list(video_folder.glob("*.mp4")) + list(video_folder.glob("*.MP4"))
    print(f"Found {len(video_files)} video files:")
    for video in video_files:
        print(f"  - {video.name}")
    
    if not video_files:
        print("No MP4 videos found in the video folder.")
        return False
    
    # Create pipeline
    pipeline = FaceRecognitionPipeline(str(work_dir))
    
    try:
        print("\\nStarting demo pipeline...")
        
        # Step 1: Extract frames (limited for demo)
        print("\\n1. Extracting frames from videos...")
        frame_paths = pipeline.extract_frames(
            str(video_folder), 
            person_name, 
            frame_interval=30,  # Extract fewer frames for demo
            max_frames_per_video=20  # Limit frames per video
        )
        
        if not frame_paths:
            print("No frames extracted. Demo failed.")
            return False
        
        print(f"Extracted {len(frame_paths)} frames for demo")
        
        # Step 2: Detect faces
        print("\\n2. Detecting faces in frames...")
        detection_results = pipeline.detect_faces(frame_paths, person_name)
        
        if not detection_results:
            print("Face detection failed. Demo failed.")
            return False
        
        # Show detection summary
        print(f"Detection Results:")
        print(f"  - Total frames processed: {detection_results['total_frames']}")
        print(f"  - Frames with faces: {detection_results['frames_with_faces']}")
        print(f"  - Total faces detected: {detection_results['total_faces']}")
        
        if detection_results['frames_with_faces'] == 0:
            print("No faces detected in any frame. Demo completed.")
            print("This might be normal if the videos don't contain clear face shots.")
            return True
        
        # Step 3: Show sample results
        print("\\n3. Sample detection results:")
        sample_count = 0
        for result in detection_results['detection_results']:
            if result['num_faces'] > 0 and sample_count < 3:
                frame_name = Path(result['image_path']).name
                print(f"  - {frame_name}: {result['num_faces']} face(s) detected")
                sample_count += 1
        
        print("\\n=" * 60)
        print("DEMO COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print(f"Demo workspace: {work_dir}")
        print(f"Annotated frames: {work_dir / 'annotated_frames'}")
        print("\\nNext steps:")
        print("1. Review the annotated images in the annotated_frames folder")
        print("2. Run the full pipeline for complete training:")
        print(f'   python main.py --mode full --video-folder "G:/HOD/videos" --person-name "YourName"')
        
        return True
        
    except Exception as e:
        print(f"Demo failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = demo()
    sys.exit(0 if success else 1)
