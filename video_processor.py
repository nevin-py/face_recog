import cv2
import os
import numpy as np
from pathlib import Path
import logging

class VideoProcessor:
    """Handles video processing and frame extraction."""
    
    def __init__(self, output_dir="extracted_frames"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def extract_frames(self, video_path, person_name, frame_interval=5, max_frames=None):
        """
        Extract frames from video at specified intervals.
        
        Args:
            video_path (str): Path to the video file
            person_name (str): Name of the person (for folder organization)
            frame_interval (int): Extract every nth frame
            max_frames (int): Maximum number of frames to extract
        
        Returns:
            list: Paths to extracted frames
        """
        video_path = Path(video_path)
        if not video_path.exists():
            self.logger.error(f"Video file not found: {video_path}")
            return []
        
        # Create person-specific directory
        person_dir = self.output_dir / person_name
        person_dir.mkdir(exist_ok=True)
        
        # Open video
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            self.logger.error(f"Failed to open video: {video_path}")
            return []
        
        frame_paths = []
        frame_count = 0
        extracted_count = 0
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        
        self.logger.info(f"Processing video: {video_path.name}")
        self.logger.info(f"Total frames: {total_frames}, FPS: {fps}")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Extract frame at specified interval
                if frame_count % frame_interval == 0:
                    frame_filename = f"{person_name}_{video_path.stem}_frame_{extracted_count:06d}.jpg"
                    frame_path = person_dir / frame_filename
                    
                    # Save frame
                    cv2.imwrite(str(frame_path), frame)
                    frame_paths.append(str(frame_path))
                    extracted_count += 1
                    
                    # Stop if max frames reached
                    if max_frames and extracted_count >= max_frames:
                        break
                
                frame_count += 1
                
                # Progress update every 100 frames
                if frame_count % 100 == 0:
                    progress = (frame_count / total_frames) * 100
                    self.logger.info(f"Progress: {progress:.1f}% ({frame_count}/{total_frames})")
        
        finally:
            cap.release()
        
        self.logger.info(f"Extracted {extracted_count} frames to {person_dir}")
        return frame_paths
    
    def process_video_folder(self, folder_path, person_name, frame_interval=5, max_frames_per_video=None):
        """
        Process all MP4 videos in a folder.
        
        Args:
            folder_path (str): Path to folder containing videos
            person_name (str): Name of the person
            frame_interval (int): Extract every nth frame
            max_frames_per_video (int): Maximum frames per video
        
        Returns:
            list: All extracted frame paths
        """
        folder_path = Path(folder_path)
        if not folder_path.exists():
            self.logger.error(f"Folder not found: {folder_path}")
            return []
        
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv']
        video_files = []
        
        for ext in video_extensions:
            video_files.extend(folder_path.glob(f"*{ext}"))
            video_files.extend(folder_path.glob(f"*{ext.upper()}"))
        
        if not video_files:
            self.logger.warning(f"No video files found in {folder_path}")
            return []
        
        all_frame_paths = []
        
        for video_file in video_files:
            self.logger.info(f"Processing video: {video_file.name}")
            frame_paths = self.extract_frames(
                video_file, 
                person_name, 
                frame_interval, 
                max_frames_per_video
            )
            all_frame_paths.extend(frame_paths)
        
        self.logger.info(f"Total frames extracted: {len(all_frame_paths)}")
        return all_frame_paths
    
    def get_video_info(self, video_path):
        """Get basic information about a video file."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None
        
        info = {
            'total_frames': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            'fps': cap.get(cv2.CAP_PROP_FPS),
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'duration': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / cap.get(cv2.CAP_PROP_FPS)
        }
        
        cap.release()
        return info

if __name__ == "__main__":
    # Example usage
    processor = VideoProcessor("extracted_frames")
    
    # Process a single video
    # frame_paths = processor.extract_frames("path/to/video.mp4", "person_name", frame_interval=10)
    
    # Process all videos in a folder
    # frame_paths = processor.process_video_folder("path/to/video/folder", "person_name", frame_interval=10)
    
    print("Video processor ready!")
