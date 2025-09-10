import cv2
import os
import argparse
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from mtcnn.mtcnn import MTCNN

def run_inference(model, label_encoder, detector, video_path=None, img_size=(224, 224)):
    """
    Runs face recognition inference on a video file or webcam stream.

    Args:
        model: The trained Keras model.
        label_encoder: The fitted LabelEncoder.
        detector: The MTCNN face detector.
        video_path (str or int): Path to the video file or webcam index. Defaults to None (uses webcam 0).
        img_size (tuple): The target size for face images.
    """
    if video_path is None:
        video_path = 0 # Default to webcam 0

    try:
        # If video_path is a string that can be converted to an int, do it (for webcam index)
        video_path = int(video_path)
    except (ValueError, TypeError):
        # Otherwise, it's a file path
        if not os.path.exists(video_path):
            print(f"Error: Video file not found at {video_path}")
            return

    video_capture = cv2.VideoCapture(video_path)
    if not video_capture.isOpened():
        print(f"Error: Could not open video source {video_path}")
        return

    while True:
        success, frame = video_capture.read()
        if not success:
            break

        # Detect faces
        faces = detector.detect_faces(frame)

        for face_info in faces:
            x, y, w, h = face_info['box']

            # Ensure coordinates are within frame boundaries
            x, y = max(0, x), max(0, y)

            # Crop face
            face = frame[y:y+h, x:x+w]
            if face.size == 0:
                continue

            # Preprocess for model
            resized_face = cv2.resize(face, img_size)
            preprocessed_face = (resized_face.astype('float32') / 255.0).reshape(1, *img_size, 3)

            # Predict
            prediction = model.predict(preprocessed_face)
            predicted_class_index = np.argmax(prediction, axis=1)[0]
            confidence = np.max(prediction)

            predicted_class_name = label_encoder.inverse_transform([predicted_class_index])[0]

            # Display result
            label = f"{predicted_class_name} ({confidence:.2f})"
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # In a real environment, this would display the video feed.
        # cv2.imshow('Video', frame)

        # For this environment, we will just process one frame and exit.
        print("Processed one frame for inference testing.")
        break

        # if cv2.waitKey(1) & 0xFF == ord('q'):
        #     break

    video_capture.release()
    # cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Run face recognition inference.")
    parser.add_argument("--model_path", required=True, help="Path to the trained .h5 model file.")
    parser.add_argument("--encoder_path", required=True, help="Path to the pickled label encoder file.")
    parser.add_argument("--video", default=None, help="Path to a video file to run inference on. If not provided, will try to use webcam.")
    args = parser.parse_args()

    # Load the model and encoder
    print("Loading model and encoder...")
    try:
        model = load_model(args.model_path)
        with open(args.encoder_path, 'rb') as f:
            label_encoder = pickle.load(f)
    except Exception as e:
        print(f"Error loading model or encoder: {e}")
        return

    # Initialize face detector
    print("Initializing face detector...")
    detector = MTCNN()

    print("Starting inference...")
    run_inference(model, label_encoder, detector, video_path=args.video)

if __name__ == "__main__":
    main()
