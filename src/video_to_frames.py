import cv2
import os
import argparse

def extract_frames(video_path, output_folder, max_frames=None):
    """
    Extracts frames from a video file and saves them as images.

    Args:
        video_path (str): The path to the video file.
        output_folder (str): The folder where the frames will be saved.
        max_frames (int, optional): The maximum number of frames to extract. Defaults to None (all frames).
    """
    if not os.path.exists(video_path):
        print(f"Error: Video file not found at {video_path}")
        return

    video_capture = cv2.VideoCapture(video_path)
    if not video_capture.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return

    video_name = os.path.splitext(os.path.basename(video_path))[0]
    video_output_folder = os.path.join(output_folder, video_name)
    os.makedirs(video_output_folder, exist_ok=True)

    frame_count = 0
    while True:
        success, frame = video_capture.read()
        if not success or (max_frames is not None and frame_count >= max_frames):
            break

        frame_filename = os.path.join(video_output_folder, f"frame_{frame_count:04d}.jpg")
        cv2.imwrite(frame_filename, frame)
        frame_count += 1

    video_capture.release()
    print(f"Extracted {frame_count} frames from {video_path} to {video_output_folder}")


def main():
    """
    Main function to parse command-line arguments and process videos.
    """
    parser = argparse.ArgumentParser(description="Extract frames from videos.")
    parser.add_argument("video_folder", help="The folder containing the video files.")
    parser.add_argument("output_folder", help="The folder where the frames will be saved.")
    parser.add_argument("--max_frames", type=int, default=None, help="Maximum number of frames to extract from each video.")
    args = parser.parse_args()

    if not os.path.isdir(args.video_folder):
        print(f"Error: Video folder not found at {args.video_folder}")
        return

    os.makedirs(args.output_folder, exist_ok=True)

    for filename in os.listdir(args.video_folder):
        if filename.endswith(".mp4"):
            video_path = os.path.join(args.video_folder, filename)
            extract_frames(video_path, args.output_folder, args.max_frames)

if __name__ == "__main__":
    main()
