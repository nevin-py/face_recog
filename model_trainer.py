import cv2
import numpy as np
import json
import pickle
from pathlib import Path
import logging
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import face_recognition
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import matplotlib.pyplot as plt

class LightweightFaceRecognitionTrainer:
    """Train a lightweight face recognition model for Raspberry Pi 4."""
    
    def __init__(self, model_dir="models"):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        
        self.face_encodings = []
        self.labels = []
        self.label_encoder = LabelEncoder()
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def load_training_data(self, good_frames_path, manual_annotations_path=None, person_name="target_person"):
        """
        Load and prepare training data.
        
        Args:
            good_frames_path (str): Path to good_frames.json
            manual_annotations_path (str): Path to manual annotations (optional)
            person_name (str): Name of the target person
        """
        self.logger.info("Loading training data...")
        
        # Load good frames (positive examples)
        positive_encodings = self._load_good_frames(good_frames_path, person_name)
        
        # Load manually annotated frames (if available)
        if manual_annotations_path and Path(manual_annotations_path).exists():
            manual_encodings = self._load_manual_annotations(manual_annotations_path, person_name)
            positive_encodings.extend(manual_encodings)
        
        # Generate negative examples (non-target faces)
        negative_encodings = self._generate_negative_examples(positive_encodings)
        
        # Combine all data
        self.face_encodings = positive_encodings + negative_encodings
        self.labels = ([person_name] * len(positive_encodings) + 
                      ["unknown"] * len(negative_encodings))
        
        self.logger.info(f"Training data loaded:")
        self.logger.info(f"  - Positive examples: {len(positive_encodings)}")
        self.logger.info(f"  - Negative examples: {len(negative_encodings)}")
        self.logger.info(f"  - Total samples: {len(self.face_encodings)}")
    
    def _load_good_frames(self, good_frames_path, person_name):
        """Load face encodings from good frames."""
        encodings = []
        
        try:
            with open(good_frames_path, 'r') as f:
                good_frames_data = json.load(f)
            
            # Handle dictionary format from export
            for frame_path, frame_data in good_frames_data.items():
                faces = frame_data.get('faces', [])
                for face in faces:
                    encoding = face.get('encoding')
                    if encoding:
                        encodings.append(np.array(encoding))
            
            self.logger.info(f"Loaded {len(encodings)} encodings from good frames")
            
        except Exception as e:
            self.logger.error(f"Error loading good frames: {e}")
        
        return encodings
    
    def _load_manual_annotations(self, annotations_path, person_name):
        """Load face encodings from manually annotated frames."""
        encodings = []
        
        try:
            with open(annotations_path, 'r') as f:
                annotation_data = json.load(f)
            
            for frame_data in annotation_data.get('annotated_frames', []):
                image_path = frame_data['image_path']
                bboxes = frame_data['annotations']
                
                # Load image and extract face encodings
                image = face_recognition.load_image_file(image_path)
                
                for bbox in bboxes:
                    x1, y1, x2, y2 = bbox
                    # Convert to face_recognition format (top, right, bottom, left)
                    face_location = (y1, x2, y2, x1)
                    
                    # Extract encoding
                    face_encodings = face_recognition.face_encodings(image, [face_location])
                    if face_encodings:
                        encodings.append(face_encodings[0])
            
            self.logger.info(f"Loaded {len(encodings)} encodings from manual annotations")
            
        except Exception as e:
            self.logger.error(f"Error loading manual annotations: {e}")
        
        return encodings
    
    def _generate_negative_examples(self, positive_encodings, num_negatives=None):
        """Generate negative examples by creating synthetic variations."""
        if not positive_encodings:
            return []
        
        if num_negatives is None:
            num_negatives = len(positive_encodings)  # Equal number of negatives
        
        negative_encodings = []
        positive_array = np.array(positive_encodings)
        
        # Method 1: Add noise to positive examples
        noise_factor = 0.1
        for i in range(num_negatives // 2):
            idx = np.random.randint(0, len(positive_encodings))
            base_encoding = positive_array[idx]
            noise = np.random.normal(0, noise_factor, base_encoding.shape)
            negative_encoding = base_encoding + noise
            negative_encodings.append(negative_encoding)
        
        # Method 2: Create random combinations of positive features
        for i in range(num_negatives - len(negative_encodings)):
            # Select two random positive examples
            idx1, idx2 = np.random.choice(len(positive_encodings), 2, replace=False)
            
            # Create a weighted combination
            weight = np.random.uniform(0.3, 0.7)
            combined = weight * positive_array[idx1] + (1 - weight) * positive_array[idx2]
            
            # Add some noise
            noise = np.random.normal(0, 0.05, combined.shape)
            negative_encoding = combined + noise
            negative_encodings.append(negative_encoding)
        
        self.logger.info(f"Generated {len(negative_encodings)} negative examples")
        return negative_encodings
    
    def train_svm_model(self, test_size=0.2, random_state=42):
        """Train an SVM model for face recognition."""
        if not self.face_encodings:
            raise ValueError("No training data loaded. Call load_training_data first.")
        
        self.logger.info("Training SVM model...")
        
        # Prepare data
        X = np.array(self.face_encodings)
        y = np.array(self.labels)
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=test_size, random_state=random_state, stratify=y_encoded
        )
        
        # Train SVM with optimized parameters for speed
        svm_model = SVC(
            kernel='rbf',
            C=1.0,
            gamma='scale',
            probability=True,
            class_weight='balanced'
        )
        
        svm_model.fit(X_train, y_train)
        
        # Evaluate model
        y_pred = svm_model.predict(X_test)
        
        self.logger.info("SVM Model Performance:")
        self.logger.info(f"\n{classification_report(y_test, y_pred, target_names=self.label_encoder.classes_)}")
        
        # Save model
        model_path = self.model_dir / "face_recognition_svm.pkl"
        with open(model_path, 'wb') as f:
            pickle.dump({
                'model': svm_model,
                'label_encoder': self.label_encoder,
                'model_type': 'svm'
            }, f)
        
        self.logger.info(f"SVM model saved to {model_path}")
        return svm_model
    
    def train_neural_network(self, test_size=0.2, random_state=42, epochs=100, batch_size=32):
        """Train a lightweight neural network for face recognition."""
        if not self.face_encodings:
            raise ValueError("No training data loaded. Call load_training_data first.")
        
        self.logger.info("Training neural network model...")
        
        # Prepare data
        X = np.array(self.face_encodings)
        y = np.array(self.labels)
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        num_classes = len(self.label_encoder.classes_)
        
        # Convert to categorical
        y_categorical = tf.keras.utils.to_categorical(y_encoded, num_classes)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_categorical, test_size=test_size, random_state=random_state
        )
        
        # Create lightweight model optimized for Raspberry Pi
        model = Sequential([
            Dense(64, activation='relu', input_shape=(128,)),  # Face encodings are 128-dim
            BatchNormalization(),
            Dropout(0.3),
            
            Dense(32, activation='relu'),
            BatchNormalization(),
            Dropout(0.2),
            
            Dense(16, activation='relu'),
            Dropout(0.1),
            
            Dense(num_classes, activation='softmax')
        ])
        
        # Compile model with efficient optimizer
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Callbacks
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        )
        
        model_checkpoint = ModelCheckpoint(
            str(self.model_dir / "best_nn_model.h5"),
            monitor='val_accuracy',
            save_best_only=True,
            save_weights_only=False
        )
        
        # Train model
        history = model.fit(
            X_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=(X_test, y_test),
            callbacks=[early_stopping, model_checkpoint],
            verbose=1
        )
        
        # Evaluate model
        test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
        
        self.logger.info(f"Neural Network Model Performance:")
        self.logger.info(f"  - Test Accuracy: {test_accuracy:.4f}")
        self.logger.info(f"  - Test Loss: {test_loss:.4f}")
        
        # Save model in TensorFlow Lite format for Raspberry Pi
        tflite_model_path = self.model_dir / "face_recognition_model.tflite"
        self._convert_to_tflite(model, tflite_model_path)
        
        # Save label encoder
        label_encoder_path = self.model_dir / "label_encoder.pkl"
        with open(label_encoder_path, 'wb') as f:
            pickle.dump(self.label_encoder, f)
        
        # Plot training history
        self._plot_training_history(history)
        
        self.logger.info(f"Neural network model saved to {self.model_dir}")
        return model, history
    
    def _convert_to_tflite(self, model, output_path):
        """Convert Keras model to TensorFlow Lite format."""
        try:
            converter = tf.lite.TFLiteConverter.from_keras_model(model)
            
            # Optimize for size and latency (good for Raspberry Pi)
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            
            # Convert
            tflite_model = converter.convert()
            
            # Save
            with open(output_path, 'wb') as f:
                f.write(tflite_model)
            
            self.logger.info(f"TensorFlow Lite model saved to {output_path}")
            
        except Exception as e:
            self.logger.error(f"Error converting to TensorFlow Lite: {e}")
    
    def _plot_training_history(self, history):
        """Plot training history."""
        try:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
            
            # Plot accuracy
            ax1.plot(history.history['accuracy'], label='Training Accuracy')
            ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
            ax1.set_title('Model Accuracy')
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Accuracy')
            ax1.legend()
            ax1.grid(True)
            
            # Plot loss
            ax2.plot(history.history['loss'], label='Training Loss')
            ax2.plot(history.history['val_loss'], label='Validation Loss')
            ax2.set_title('Model Loss')
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Loss')
            ax2.legend()
            ax2.grid(True)
            
            plt.tight_layout()
            plt.savefig(self.model_dir / "training_history.png", dpi=150, bbox_inches='tight')
            plt.close()
            
            self.logger.info("Training history plot saved")
            
        except Exception as e:
            self.logger.error(f"Error plotting training history: {e}")
    
    def create_model_info(self, person_name):
        """Create model information file."""
        model_info = {
            'person_name': person_name,
            'model_types': ['svm', 'neural_network', 'tflite'],
            'face_encoding_dim': 128,
            'num_classes': len(self.label_encoder.classes_),
            'class_names': self.label_encoder.classes_.tolist(),
            'training_samples': len(self.face_encodings),
            'created_date': str(Path(__file__).stat().st_mtime)
        }
        
        info_path = self.model_dir / "model_info.json"
        with open(info_path, 'w') as f:
            json.dump(model_info, f, indent=2)
        
        self.logger.info(f"Model info saved to {info_path}")

if __name__ == "__main__":
    # Example usage
    trainer = LightweightFaceRecognitionTrainer()
    
    # Load training data
    # trainer.load_training_data("training_data/good_frames.json", 
    #                           "training_data/manual_annotations.json", 
    #                           "John_Doe")
    
    # Train models
    # svm_model = trainer.train_svm_model()
    # nn_model, history = trainer.train_neural_network(epochs=50)
    
    # Create model info
    # trainer.create_model_info("John_Doe")
    
    print("Model trainer ready!")
