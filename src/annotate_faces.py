import cv2
import os
import argparse
from mtcnn.mtcnn import MTCNN

def annotate_faces(input_folder, output_folder):
    """
    Detects faces in images, annotates them with bounding boxes, and saves the results.

    Args:
        input_folder (str): The folder containing the images to process.
        output_folder (str): The folder where the annotated images and bounding box data will be saved.
    """
    if not os.path.isdir(input_folder):
        print(f"Error: Input folder not found at {input_folder}")
        return

    os.makedirs(output_folder, exist_ok=True)
    detector = MTCNN()

    for person_folder in os.listdir(input_folder):
        person_folder_path = os.path.join(input_folder, person_folder)
        if not os.path.isdir(person_folder_path):
            continue

        output_person_folder = os.path.join(output_folder, person_folder)
        os.makedirs(output_person_folder, exist_ok=True)

        for filename in os.listdir(person_folder_path):
            if not filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue

            image_path = os.path.join(person_folder_path, filename)
            image = cv2.imread(image_path)
            if image is None:
                print(f"Warning: Could not read image {image_path}")
                continue

            faces = detector.detect_faces(image)

            if not faces:
                print(f"No faces detected in {filename}")
                continue

            annotated_image = image.copy()
            bounding_box_data = []

            for i, face in enumerate(faces):
                x, y, width, height = face['box']
                cv2.rectangle(annotated_image, (x, y), (x + width, y + height), (0, 255, 0), 2)
                bounding_box_data.append(f"{i} {x} {y} {width} {height}\n")

            # Save annotated image
            annotated_image_filename = os.path.join(output_person_folder, filename)
            cv2.imwrite(annotated_image_filename, annotated_image)

            # Save bounding box data
            base_filename, _ = os.path.splitext(filename)
            bounding_box_filename = os.path.join(output_person_folder, f"{base_filename}.txt")
            with open(bounding_box_filename, 'w') as f:
                f.writelines(bounding_box_data)

            print(f"Annotated {filename} and saved to {output_person_folder}")


def main():
    """
    Main function to parse command-line arguments and process images.
    """
    parser = argparse.ArgumentParser(description="Detect and annotate faces in images.")
    parser.add_argument("input_folder", help="The folder containing the images to process.")
    parser.add_argument("output_folder", help="The folder where the annotated images will be saved.")
    args = parser.parse_args()

    annotate_faces(args.input_folder, args.output_folder)

if __name__ == "__main__":
    main()
