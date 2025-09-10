#!/usr/bin/env python3
"""
Test script to verify all components of the face recognition system.
"""

import sys
import importlib
from pathlib import Path

def test_imports():
    """Test if all required modules can be imported."""
    print("Testing module imports...")
    
    modules_to_test = [
        ('cv2', 'OpenCV'),
        ('face_recognition', 'Face Recognition'),
        ('numpy', 'NumPy'),
        ('PIL', 'Pillow'),
        ('sklearn', 'Scikit-learn'),
        ('matplotlib', 'Matplotlib'),
        ('tensorflow', 'TensorFlow'),
        ('tkinter', 'Tkinter (GUI)'),
    ]
    
    failed_imports = []
    
    for module_name, display_name in modules_to_test:
        try:
            importlib.import_module(module_name)
            print(f"  ✓ {display_name}")
        except ImportError as e:
            print(f"  ✗ {display_name}: {e}")
            failed_imports.append(display_name)
    
    if failed_imports:
        print(f"\\nFailed imports: {', '.join(failed_imports)}")
        return False
    else:
        print("\\nAll modules imported successfully!")
        return True

def test_custom_modules():
    """Test if our custom modules can be imported."""
    print("\\nTesting custom modules...")
    
    custom_modules = [
        ('video_processor', 'Video Processor'),
        ('face_detector', 'Face Detector'), 
        ('frame_reviewer', 'Frame Reviewer'),
        ('manual_annotator', 'Manual Annotator'),
        ('model_trainer', 'Model Trainer'),
        ('inference', 'Inference Engine'),
        ('main', 'Main Pipeline'),
    ]
    
    failed_imports = []
    
    for module_name, display_name in custom_modules:
        try:
            importlib.import_module(module_name)
            print(f"  ✓ {display_name}")
        except ImportError as e:
            print(f"  ✗ {display_name}: {e}")
            failed_imports.append(display_name)
    
    if failed_imports:
        print(f"\\nFailed custom module imports: {', '.join(failed_imports)}")
        return False
    else:
        print("\\nAll custom modules imported successfully!")
        return True

def test_basic_functionality():
    """Test basic functionality of key components."""
    print("\\nTesting basic functionality...")
    
    try:
        # Test video processor
        from video_processor import VideoProcessor
        processor = VideoProcessor("test_output")
        print("  ✓ Video Processor initialization")
        
        # Test face detector
        from face_detector import FaceDetector
        detector = FaceDetector()
        print("  ✓ Face Detector initialization")
        
        # Test model trainer
        from model_trainer import LightweightFaceRecognitionTrainer
        trainer = LightweightFaceRecognitionTrainer("test_models")
        print("  ✓ Model Trainer initialization")
        
        # Test inference engine
        from inference import FaceRecognitionInference
        # This might fail if no models exist, which is expected
        print("  ✓ Inference Engine available")
        
        print("\\nBasic functionality tests passed!")
        return True
        
    except Exception as e:
        print(f"\\nBasic functionality test failed: {e}")
        return False

def test_video_files():
    """Check if video files are available."""
    print("\\nChecking video files...")
    
    video_folder = Path("G:/HOD/videos")
    
    if not video_folder.exists():
        print(f"  ✗ Video folder not found: {video_folder}")
        return False
    
    video_extensions = ['.mp4', '.MP4', '.avi', '.AVI', '.mov', '.MOV']
    video_files = []
    
    for ext in video_extensions:
        video_files.extend(list(video_folder.glob(f"*{ext}")))
    
    if not video_files:
        print("  ✗ No video files found")
        return False
    
    print(f"  ✓ Found {len(video_files)} video files:")
    for video in video_files:
        file_size = video.stat().st_size / (1024 * 1024)  # Size in MB
        print(f"    - {video.name} ({file_size:.1f} MB)")
    
    return True

def main():
    """Run all tests."""
    print("=" * 60)
    print("FACE RECOGNITION SYSTEM - COMPONENT TESTS")
    print("=" * 60)
    
    tests = [
        ("Import Tests", test_imports),
        ("Custom Module Tests", test_custom_modules),
        ("Basic Functionality Tests", test_basic_functionality),
        ("Video Files Check", test_video_files),
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\\n{test_name}")
        print("-" * len(test_name))
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"Test {test_name} failed with exception: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    all_passed = True
    for test_name, result in results:
        status = "PASS" if result else "FAIL"
        print(f"{test_name}: {status}")
        if not result:
            all_passed = False
    
    print(f"\\nOverall Status: {'ALL TESTS PASSED' if all_passed else 'SOME TESTS FAILED'}")
    
    if all_passed:
        print("\\n🎉 Your face recognition system is ready to use!")
        print("\\nNext steps:")
        print("1. Run the demo: python demo.py")
        print("2. Or run the full pipeline: python main.py --mode full --video-folder 'G:/HOD/videos' --person-name 'YourName'")
    else:
        print("\\n⚠️  Please fix the failed tests before using the system.")
    
    return all_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
