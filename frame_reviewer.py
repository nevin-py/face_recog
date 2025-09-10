import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import cv2
import json
import os
from pathlib import Path
import logging

class FrameReviewer:
    """Interactive GUI for reviewing and classifying frames."""
    
    def __init__(self, detection_results_path):
        self.detection_results_path = detection_results_path
        self.detection_results = self.load_detection_results()
        self.current_frame_index = 0
        self.classifications = {}
        self.current_photo = None  # Store current photo reference
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        
        # Initialize GUI
        self.root = tk.Tk()
        self.root.title("Face Recognition Frame Reviewer")
        self.root.geometry("1000x800")
        
        self.setup_gui()
        self.load_classifications()
        self.display_current_frame()
    
    def load_detection_results(self):
        """Load detection results from JSON file."""
        try:
            with open(self.detection_results_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            self.logger.error(f"Error loading detection results: {e}")
            return {'detection_results': []}
    
    def setup_gui(self):
        """Setup the GUI components."""
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky="nsew")
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(1, weight=1)
        
        # Info panel
        info_frame = ttk.LabelFrame(main_frame, text="Frame Information", padding="5")
        info_frame.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 10))
        
        self.info_label = ttk.Label(info_frame, text="", font=("Arial", 10))
        self.info_label.pack(anchor=tk.W)
        
        # Image display
        self.image_label = ttk.Label(main_frame)
        self.image_label.grid(row=1, column=0, columnspan=2, pady=(0, 10))
        
        # Control panel
        control_frame = ttk.Frame(main_frame)
        control_frame.grid(row=2, column=0, columnspan=2, sticky="ew")
        
        # Navigation buttons
        nav_frame = ttk.Frame(control_frame)
        nav_frame.pack(side=tk.LEFT)
        
        ttk.Button(nav_frame, text="<< Previous", command=self.previous_frame).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(nav_frame, text="Next >>", command=self.next_frame).pack(side=tk.LEFT)
        
        # Classification buttons
        class_frame = ttk.LabelFrame(control_frame, text="Classification", padding="5")
        class_frame.pack(side=tk.RIGHT)
        
        ttk.Button(class_frame, text="Good", command=lambda: self.classify_frame("good"), 
                  style="Good.TButton").pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(class_frame, text="Bad", command=lambda: self.classify_frame("bad"), 
                  style="Bad.TButton").pack(side=tk.LEFT)
        
        # Progress bar
        progress_frame = ttk.Frame(main_frame)
        progress_frame.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        
        ttk.Label(progress_frame, text="Progress:").pack(side=tk.LEFT)
        self.progress_bar = ttk.Progressbar(progress_frame, length=400)
        self.progress_bar.pack(side=tk.LEFT, padx=(5, 0), fill=tk.X, expand=True)
        
        self.progress_label = ttk.Label(progress_frame, text="")
        self.progress_label.pack(side=tk.RIGHT)
        
        # Menu
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="File", menu=file_menu)
        file_menu.add_command(label="Save Classifications", command=self.save_classifications)
        file_menu.add_command(label="Load Classifications", command=self.load_classifications)
        file_menu.add_command(label="Export Results", command=self.export_results)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.root.quit)
        
        # Configure styles
        style = ttk.Style()
        style.configure("Good.TButton", foreground="green")
        style.configure("Bad.TButton", foreground="red")
        
        # Bind keyboard shortcuts
        self.root.bind('<Left>', lambda e: self.previous_frame())
        self.root.bind('<Right>', lambda e: self.next_frame())
        self.root.bind('<g>', lambda e: self.classify_frame("good"))
        self.root.bind('<b>', lambda e: self.classify_frame("bad"))
        self.root.bind('<s>', lambda e: self.save_classifications())
    
    def display_current_frame(self):
        """Display the current frame with annotations."""
        if not self.detection_results['detection_results']:
            self.info_label.config(text="No frames to review")
            return
        
        current_result = self.detection_results['detection_results'][self.current_frame_index]
        
        # Update info label
        frame_name = Path(current_result['image_path']).name
        num_faces = current_result.get('num_faces', 0)
        classification = self.classifications.get(current_result['image_path'], "Unclassified")
        
        info_text = (f"Frame: {frame_name} | "
                    f"Faces detected: {num_faces} | "
                    f"Classification: {classification}")
        self.info_label.config(text=info_text)
        
        # Load and display image
        image_path = current_result.get('annotated_path', current_result['image_path'])
        
        try:
            # Load image
            image = Image.open(image_path)
            
            # Resize image to fit display
            display_size = (800, 600)
            image.thumbnail(display_size, Image.Resampling.LANCZOS)
            
            # Convert to PhotoImage
            photo = ImageTk.PhotoImage(image)
            
            # Update label
            self.image_label.config(image=photo)
            # Keep a reference to prevent garbage collection
            self.current_photo = photo
            
        except Exception as e:
            self.logger.error(f"Error loading image {image_path}: {e}")
            self.image_label.config(text=f"Error loading image: {e}")
        
        # Update progress
        progress = (self.current_frame_index + 1) / len(self.detection_results['detection_results'])
        self.progress_bar['value'] = progress * 100
        
        progress_text = (f"{self.current_frame_index + 1}/"
                        f"{len(self.detection_results['detection_results'])}")
        self.progress_label.config(text=progress_text)
    
    def previous_frame(self):
        """Navigate to previous frame."""
        if self.current_frame_index > 0:
            self.current_frame_index -= 1
            self.display_current_frame()
    
    def next_frame(self):
        """Navigate to next frame."""
        if self.current_frame_index < len(self.detection_results['detection_results']) - 1:
            self.current_frame_index += 1
            self.display_current_frame()
    
    def classify_frame(self, classification):
        """Classify the current frame as good or bad."""
        if not self.detection_results['detection_results']:
            return
        
        current_result = self.detection_results['detection_results'][self.current_frame_index]
        image_path = current_result['image_path']
        
        self.classifications[image_path] = classification
        
        # Update display
        self.display_current_frame()
        
        # Auto-advance to next frame
        if self.current_frame_index < len(self.detection_results['detection_results']) - 1:
            self.next_frame()
        else:
            messagebox.showinfo("Complete", "All frames have been reviewed!")
    
    def save_classifications(self):
        """Save classifications to file."""
        try:
            classifications_file = Path(self.detection_results_path).parent / "frame_classifications.json"
            
            # Add statistics
            good_count = sum(1 for c in self.classifications.values() if c == "good")
            bad_count = sum(1 for c in self.classifications.values() if c == "bad")
            unclassified = len(self.detection_results['detection_results']) - len(self.classifications)
            
            save_data = {
                'classifications': self.classifications,
                'statistics': {
                    'total_frames': len(self.detection_results['detection_results']),
                    'classified': len(self.classifications),
                    'good': good_count,
                    'bad': bad_count,
                    'unclassified': unclassified
                }
            }
            
            with open(classifications_file, 'w') as f:
                json.dump(save_data, f, indent=2)
            
            messagebox.showinfo("Saved", f"Classifications saved to {classifications_file}")
            
        except Exception as e:
            messagebox.showerror("Error", f"Error saving classifications: {e}")
    
    def load_classifications(self):
        """Load existing classifications."""
        try:
            classifications_file = Path(self.detection_results_path).parent / "frame_classifications.json"
            
            if classifications_file.exists():
                with open(classifications_file, 'r') as f:
                    data = json.load(f)
                    self.classifications = data.get('classifications', {})
                self.logger.info(f"Loaded {len(self.classifications)} existing classifications")
            
        except Exception as e:
            self.logger.warning(f"Could not load existing classifications: {e}")
    
    def export_results(self):
        """Export classification results for training."""
        try:
            export_dir = Path(self.detection_results_path).parent / "training_data"
            export_dir.mkdir(exist_ok=True)
            
            good_frames = []
            bad_frames = []
            
            for image_path, classification in self.classifications.items():
                # Find the corresponding detection result
                detection_result = next(
                    (r for r in self.detection_results['detection_results'] 
                     if r['image_path'] == image_path), None
                )
                
                if detection_result:
                    frame_data = {
                        'image_path': image_path,
                        'face_locations': detection_result['face_locations'],
                        'face_encodings': detection_result['face_encodings'],
                        'num_faces': detection_result['num_faces']
                    }
                    
                    if classification == "good":
                        good_frames.append(frame_data)
                    elif classification == "bad":
                        bad_frames.append(frame_data)
            
            # Save good and bad frame data
            with open(export_dir / "good_frames.json", 'w') as f:
                json.dump(good_frames, f, indent=2)
            
            with open(export_dir / "bad_frames.json", 'w') as f:
                json.dump(bad_frames, f, indent=2)
            
            messagebox.showinfo("Exported", 
                              f"Exported {len(good_frames)} good frames and "
                              f"{len(bad_frames)} bad frames to {export_dir}")
            
        except Exception as e:
            messagebox.showerror("Error", f"Error exporting results: {e}")
    
    def run(self):
        """Start the GUI application."""
        self.root.mainloop()

if __name__ == "__main__":
    # Example usage
    import sys
    
    if len(sys.argv) != 2:
        print("Usage: python frame_reviewer.py <path_to_detection_results.json>")
        sys.exit(1)
    
    detection_results_path = sys.argv[1]
    
    if not os.path.exists(detection_results_path):
        print(f"Detection results file not found: {detection_results_path}")
        sys.exit(1)
    
    reviewer = FrameReviewer(detection_results_path)
    reviewer.run()
