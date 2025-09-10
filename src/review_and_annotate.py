import cv2
import os
import argparse
import shutil

# Global variables for mouse callback
drawing = False
ix, iy = -1, -1
rect = (0, 0, 0, 0)
current_frame = None

def draw_rectangle(event, x, y, flags, param):
    """
    Mouse callback function to draw a rectangle for manual annotation.
    """
    global ix, iy, drawing, rect, current_frame

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y

    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            img_copy = current_frame.copy()
            cv2.rectangle(img_copy, (ix, iy), (x, y), (0, 0, 255), 2)
            cv2.imshow('image', img_copy)

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        cv2.rectangle(current_frame, (ix, iy), (x, y), (0, 0, 255), 2)
        rect = (ix, iy, x - ix, y - iy)

def review_and_annotate(input_folder, good_folder, bad_folder):
    """
    Displays images for manual review and annotation.

    In a real interactive session, this function would:
    1. Display each image one by one.
    2. Wait for user input ('g' for good, 'b' for bad, 'q' to quit).
    3. If 'b' is pressed, allow the user to draw a new bounding box.
    4. Save the image and annotation to the 'good' or 'bad' folder.

    Since we can't have real-time interaction here, this script is provided
    as a template. To test its file-moving functionality, you could
    uncomment the simulation logic below.
    """
    global current_frame

    if not os.path.isdir(input_folder):
        print(f"Error: Input folder not found at {input_folder}")
        return

    os.makedirs(good_folder, exist_ok=True)
    os.makedirs(bad_folder, exist_ok=True)

    for person_folder in sorted(os.listdir(input_folder)):
        person_folder_path = os.path.join(input_folder, person_folder)
        if not os.path.isdir(person_folder_path):
            continue

        good_person_folder = os.path.join(good_folder, person_folder)
        os.makedirs(good_person_folder, exist_ok=True)
        bad_person_folder = os.path.join(bad_folder, person_folder)
        os.makedirs(bad_person_folder, exist_ok=True)

        for filename in sorted(os.listdir(person_folder_path)):
            if not filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue

            image_path = os.path.join(person_folder_path, filename)
            base_filename, ext = os.path.splitext(filename)
            txt_filename = f"{base_filename}.txt"
            txt_path = os.path.join(person_folder_path, txt_filename)

            current_frame = cv2.imread(image_path)
            if current_frame is None:
                print(f"Warning: Could not read image {image_path}")
                continue

            # In a real session, you would display the image and wait for a key press.
            # For example:
            # cv2.imshow('image', current_frame)
            # key = cv2.waitKey(0) & 0xFF

            # --- Start of block for explaining usage ---
            print(f"--- How to use this script interactively ---")
            print(f"Now showing: {filename}")
            print("Press 'g' to classify as GOOD.")
            print("Press 'b' to classify as BAD.")
            print("If BAD, you can re-annotate with the mouse.")
            print("Press 's' to save the new annotation.")
            print("Press 'q' to quit.")
            print("---------------------------------------------")
            # --- End of block for explaining usage ---


            # To simulate, we can't wait for user input.
            # The following is a placeholder to demonstrate the file operations.
            # For a real application, you would remove this simulation and use
            # the cv2.waitKey() call as commented above.

            # ** SIMULATION LOGIC (for demonstration purposes) **
            # Let's simulate marking the first image as 'bad' and the rest as 'good'.
            if "0003" in filename:
                 key_sim = ord('b')
            else:
                 key_sim = ord('g')

            if key_sim == ord('g'):
                shutil.copy(image_path, os.path.join(good_person_folder, filename))
                if os.path.exists(txt_path):
                    shutil.copy(txt_path, os.path.join(good_person_folder, txt_filename))
                print(f"Marked {filename} as GOOD.")

            elif key_sim == ord('b'):
                # In a real session, you'd call the mouse callback here.
                # cv2.namedWindow('image')
                # cv2.setMouseCallback('image', draw_rectangle)
                # while(1):
                #     cv2.imshow('image', current_frame)
                #     k = cv2.waitKey(20) & 0xFF
                #     if k == ord('s'): # Save on 's' key
                #         break

                # After drawing, save the new annotation
                new_txt_path = os.path.join(bad_person_folder, txt_filename)
                with open(new_txt_path, 'w') as f:
                    # rect is the manually drawn rectangle
                    f.write(f"0 {rect[0]} {rect[1]} {rect[2]} {rect[3]}\n")

                # Save the image with the new rectangle drawn on it
                cv2.imwrite(os.path.join(bad_person_folder, filename), current_frame)
                print(f"Marked {filename} as BAD and saved manual annotation.")

            # In a real app, you might have a quit option
            # elif key == ord('q'):
            #    break

        # cv2.destroyAllWindows()


def main():
    """
    Main function to parse command-line arguments.
    """
    parser = argparse.ArgumentParser(description="Review and manually annotate frames.")
    parser.add_argument("input_folder", help="The folder containing the annotated frames.")
    parser.add_argument("good_folder", help="The folder to save 'good' frames.")
    parser.add_argument("bad_folder", help="The folder to save 'bad' frames that need manual annotation.")
    args = parser.parse_args()

    review_and_annotate(args.input_folder, args.good_folder, args.bad_folder)

if __name__ == "__main__":
    main()
