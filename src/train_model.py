import os
import cv2
import numpy as np
import argparse
import pickle
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Input, Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical

def load_data(data_dir, img_size=(224, 224)):
    """
    Loads images and labels from the data directory.

    Args:
        data_dir (str): The directory containing the classified 'good' frames.
        img_size (tuple): The target size for the images.

    Returns:
        tuple: A tuple containing the images and labels.
    """
    images = []
    labels = []

    person_folders = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]

    for person_name in person_folders:
        person_folder_path = os.path.join(data_dir, person_name)

        for filename in os.listdir(person_folder_path):
            if not filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue

            image_path = os.path.join(person_folder_path, filename)
            base_filename, _ = os.path.splitext(filename)
            txt_filename = f"{base_filename}.txt"
            txt_path = os.path.join(person_folder_path, txt_filename)

            if not os.path.exists(txt_path):
                print(f"Warning: Annotation file not found for {filename}, skipping.")
                continue

            image = cv2.imread(image_path)
            if image is None:
                print(f"Warning: Could not read image {image_path}, skipping.")
                continue

            with open(txt_path, 'r') as f:
                line = f.readline().strip()
                parts = line.split()
                if len(parts) < 5:
                    continue

                _, x, y, w, h = map(int, parts)

                face = image[y:y+h, x:x+w]
                if face.size == 0:
                    continue

                resized_face = cv2.resize(face, img_size)
                images.append(resized_face)
                labels.append(person_name)

    return np.array(images), np.array(labels)

def build_model(num_classes, input_shape=(224, 224, 3)):
    """
    Builds the face recognition model using MobileNetV2 as a base.

    Args:
        num_classes (int): The number of unique faces (people) to classify.
        input_shape (tuple): The shape of the input images.

    Returns:
        tensorflow.keras.models.Model: The compiled Keras model.
    """
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=input_shape)
    base_model.trainable = False  # Freeze the base model

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    predictions = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=predictions)

    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    return model

def main():
    parser = argparse.ArgumentParser(description="Train a face recognition model.")
    parser.add_argument("data_dir", help="The directory containing the 'good' classified frames.")
    parser.add_argument("model_dir", help="The directory where the trained model will be saved.")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs to train for.")
    args = parser.parse_args()

    # Load data
    print("Loading data...")
    images, labels = load_data(args.data_dir)
    if len(images) == 0:
        print("No data loaded. Exiting.")
        return

    # Encode labels
    le = LabelEncoder()
    labels_encoded = le.fit_transform(labels)
    num_classes = len(le.classes_)
    labels_categorical = to_categorical(labels_encoded, num_classes=num_classes)

    # Split data into training and validation sets
    X_train, X_val, y_train, y_val = train_test_split(images, labels_categorical, test_size=0.2, random_state=42)

    # Preprocess images for MobileNetV2
    X_train = X_train.astype('float32') / 255.0
    X_val = X_val.astype('float32') / 255.0

    # Build and train the model
    print("Building model...")
    model = build_model(num_classes)

    print("Training model...")
    model.fit(X_train, y_train,
              validation_data=(X_val, y_val),
              epochs=args.epochs,
              batch_size=8) # Small batch size for limited resources

    # Save the model and label encoder
    os.makedirs(args.model_dir, exist_ok=True)
    model.save(os.path.join(args.model_dir, "face_recognition_model.h5"))
    with open(os.path.join(args.model_dir, "label_encoder.pkl"), "wb") as f:
        pickle.dump(le, f)

    print(f"Model and label encoder saved to {args.model_dir}")

if __name__ == "__main__":
    main()
