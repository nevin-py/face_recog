import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import cv2
import numpy as np
from PIL import Image, ImageTk
import json
from pathlib import Path
import logging

class ManualAnnotator:
    """Manual annotation tool for bad frames."""
    
    def __init__(self):
        self.bad_frames = []
        self.current_frame_index = 0
        self.annotations = {}
        self.drawing = False
        self.start_x = 0
        self.start_y = 0
        self.current_bbox = None
        self.scale_factor = 1.0
        self.original_image = None
        self.display_image = None
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        
        # Initialize GUI
        self.root = tk.Tk()
        self.root.title("Manual Face Annotator")
        self.root.geometry("1200x900")
        
        self.setup_gui()
    
    def setup_gui(self):
        """Setup the GUI components."""
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky="nsew")
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(1, weight=1)
        
        # Control panel
        control_frame = ttk.Frame(main_frame)
        control_frame.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        
        # File operations
        ttk.Button(control_frame, text="Load Bad Frames", 
                  command=self.load_bad_frames).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(control_frame, text="Save Annotations", 
                  command=self.save_annotations).pack(side=tk.LEFT, padx=(0, 5))
        
        # Navigation
        nav_frame = ttk.Frame(control_frame)
        nav_frame.pack(side=tk.LEFT, padx=(20, 0))
        
        ttk.Button(nav_frame, text="<< Previous", 
                  command=self.previous_frame).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(nav_frame, text="Next >>", 
                  command=self.next_frame).pack(side=tk.LEFT)
        
        # Annotation controls
        annotation_frame = ttk.Frame(control_frame)
        annotation_frame.pack(side=tk.RIGHT)
        
        ttk.Button(annotation_frame, text="Clear All", 
                  command=self.clear_annotations).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(annotation_frame, text="Delete Last", 
                  command=self.delete_last_annotation).pack(side=tk.LEFT)
        
        # Canvas frame
        canvas_frame = ttk.Frame(main_frame)
        canvas_frame.grid(row=1, column=0, sticky="nsew")
        canvas_frame.columnconfigure(0, weight=1)
        canvas_frame.rowconfigure(0, weight=1)
        
        # Canvas with scrollbars
        self.canvas = tk.Canvas(canvas_frame, bg="white", cursor="crosshair")
        
        v_scrollbar = ttk.Scrollbar(canvas_frame, orient=tk.VERTICAL, command=self.canvas.yview)
        h_scrollbar = ttk.Scrollbar(canvas_frame, orient=tk.HORIZONTAL, command=self.canvas.xview)
        
        self.canvas.configure(yscrollcommand=v_scrollbar.set, xscrollcommand=h_scrollbar.set)
        
        self.canvas.grid(row=0, column=0, sticky="nsew")
        v_scrollbar.grid(row=0, column=1, sticky="ns")
        h_scrollbar.grid(row=1, column=0, sticky="ew")
        
        # Bind mouse events
        self.canvas.bind("<Button-1>", self.start_drawing)
        self.canvas.bind("<B1-Motion>", self.draw_rectangle)
        self.canvas.bind("<ButtonRelease-1>", self.stop_drawing)
        
        # Info panel
        info_frame = ttk.Frame(main_frame)
        info_frame.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        
        self.info_label = ttk.Label(info_frame, text="Load bad frames to start annotation")
        self.info_label.pack(side=tk.LEFT)
        
        self.progress_label = ttk.Label(info_frame, text="")
        self.progress_label.pack(side=tk.RIGHT)
        
        # Bind keyboard shortcuts
        self.root.bind('<Left>', lambda e: self.previous_frame())
        self.root.bind('<Right>', lambda e: self.next_frame())
        self.root.bind('<Delete>', lambda e: self.delete_last_annotation())
        self.root.bind('<Control-s>', lambda e: self.save_annotations())
    
    def load_bad_frames(self):
        """Load bad frames from JSON file."""
        file_path = filedialog.askopenfilename(
            title="Select bad frames JSON file",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        
        if not file_path:
            return
        
        try:
            with open(file_path, 'r') as f:
                self.bad_frames = json.load(f)
            
            if not self.bad_frames:
                messagebox.showwarning("Warning", "No bad frames found in the file.")
                return
            
            self.current_frame_index = 0
            self.annotations = {}
            self.display_current_frame()
            
            messagebox.showinfo("Success", f"Loaded {len(self.bad_frames)} bad frames for annotation.")
            
        except Exception as e:
            messagebox.showerror("Error", f"Error loading bad frames: {e}")
    
    def display_current_frame(self):
        """Display the current frame for annotation."""
        if not self.bad_frames:
            return
        
        current_frame = self.bad_frames[self.current_frame_index]
        image_path = current_frame['image_path']
        
        try:
            # Load original image
            self.original_image = cv2.imread(image_path)
            if self.original_image is None:
                raise Exception(f"Could not load image: {image_path}")
            
            # Convert BGR to RGB for PIL
            rgb_image = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_image)
            
            # Calculate scale factor to fit canvas
            canvas_width = self.canvas.winfo_width() or 800
            canvas_height = self.canvas.winfo_height() or 600
            
            img_width, img_height = pil_image.size
            scale_x = canvas_width / img_width
            scale_y = canvas_height / img_height
            self.scale_factor = min(scale_x, scale_y, 1.0)  # Don't upscale
            
            # Resize image for display
            new_width = int(img_width * self.scale_factor)
            new_height = int(img_height * self.scale_factor)
            
            self.display_image = pil_image.resize((new_width, new_height), Image.Resampling.LANCZOS)
            self.photo = ImageTk.PhotoImage(self.display_image)
            
            # Clear canvas and display image
            self.canvas.delete("all")
            self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo)
            
            # Configure scroll region
            self.canvas.configure(scrollregion=self.canvas.bbox("all"))
            
            # Draw existing annotations
            self.draw_existing_annotations()
            
            # Update info
            frame_name = Path(image_path).name
            num_annotations = len(self.annotations.get(image_path, []))
            
            info_text = f"Frame: {frame_name} | Annotations: {num_annotations}"
            self.info_label.config(text=info_text)
            
            progress_text = f"{self.current_frame_index + 1}/{len(self.bad_frames)}"
            self.progress_label.config(text=progress_text)
            
        except Exception as e:
            self.logger.error(f"Error displaying frame: {e}")
            messagebox.showerror("Error", f"Error displaying frame: {e}")
    
    def draw_existing_annotations(self):
        """Draw existing annotations on the current frame."""
        if not self.bad_frames:
            return
        
        image_path = self.bad_frames[self.current_frame_index]['image_path']
        annotations = self.annotations.get(image_path, [])
        
        for annotation in annotations:
            x1, y1, x2, y2 = annotation
            # Scale coordinates for display
            x1_scaled = int(x1 * self.scale_factor)
            y1_scaled = int(y1 * self.scale_factor)
            x2_scaled = int(x2 * self.scale_factor)
            y2_scaled = int(y2 * self.scale_factor)
            
            self.canvas.create_rectangle(
                x1_scaled, y1_scaled, x2_scaled, y2_scaled,
                outline="red", width=2, tags="annotation"
            )
    
    def start_drawing(self, event):
        """Start drawing a bounding box."""
        self.drawing = True
        self.start_x = self.canvas.canvasx(event.x)
        self.start_y = self.canvas.canvasy(event.y)
        
        # Remove current bbox if exists
        if self.current_bbox:
            self.canvas.delete(self.current_bbox)
            self.current_bbox = None
    
    def draw_rectangle(self, event):
        """Draw rectangle while dragging."""
        if not self.drawing:
            return
        
        current_x = self.canvas.canvasx(event.x)
        current_y = self.canvas.canvasy(event.y)
        
        # Remove previous rectangle
        if self.current_bbox:
            self.canvas.delete(self.current_bbox)
        
        # Draw new rectangle
        self.current_bbox = self.canvas.create_rectangle(
            self.start_x, self.start_y, current_x, current_y,
            outline="green", width=2
        )
    
    def stop_drawing(self, event):
        """Finish drawing and save annotation."""
        if not self.drawing or not self.bad_frames:
            return
        
        self.drawing = False
        
        end_x = self.canvas.canvasx(event.x)
        end_y = self.canvas.canvasy(event.y)
        
        # Calculate original image coordinates
        x1_orig = int(min(self.start_x, end_x) / self.scale_factor)
        y1_orig = int(min(self.start_y, end_y) / self.scale_factor)
        x2_orig = int(max(self.start_x, end_x) / self.scale_factor)
        y2_orig = int(max(self.start_y, end_y) / self.scale_factor)
        
        # Validate annotation size
        width = x2_orig - x1_orig
        height = y2_orig - y1_orig
        
        if width < 10 or height < 10:
            if self.current_bbox:
                self.canvas.delete(self.current_bbox)
                self.current_bbox = None
            messagebox.showwarning("Warning", "Annotation too small. Minimum size is 10x10 pixels.")
            return
        
        # Save annotation
        image_path = self.bad_frames[self.current_frame_index]['image_path']
        
        if image_path not in self.annotations:
            self.annotations[image_path] = []
        
        self.annotations[image_path].append([x1_orig, y1_orig, x2_orig, y2_orig])
        
        # Redraw with permanent color
        if self.current_bbox:
            self.canvas.delete(self.current_bbox)
            self.current_bbox = None
        
        self.draw_existing_annotations()
        
        # Update info
        num_annotations = len(self.annotations[image_path])
        frame_name = Path(image_path).name
        info_text = f"Frame: {frame_name} | Annotations: {num_annotations}"
        self.info_label.config(text=info_text)
    
    def clear_annotations(self):
        """Clear all annotations for current frame."""
        if not self.bad_frames:
            return
        
        image_path = self.bad_frames[self.current_frame_index]['image_path']
        
        if image_path in self.annotations:
            del self.annotations[image_path]
        
        # Remove annotation rectangles from canvas
        self.canvas.delete("annotation")
        
        # Update info
        self.info_label.config(text=f"Frame: {Path(image_path).name} | Annotations: 0")
    
    def delete_last_annotation(self):
        """Delete the last annotation for current frame."""
        if not self.bad_frames:
            return
        
        image_path = self.bad_frames[self.current_frame_index]['image_path']
        
        if image_path in self.annotations and self.annotations[image_path]:
            self.annotations[image_path].pop()
            
            # If no annotations left, remove the key
            if not self.annotations[image_path]:
                del self.annotations[image_path]
            
            # Redraw
            self.canvas.delete("annotation")
            self.draw_existing_annotations()
            
            # Update info
            num_annotations = len(self.annotations.get(image_path, []))
            frame_name = Path(image_path).name
            info_text = f"Frame: {frame_name} | Annotations: {num_annotations}"
            self.info_label.config(text=info_text)
    
    def previous_frame(self):
        """Navigate to previous frame."""
        if self.current_frame_index > 0:
            self.current_frame_index -= 1
            self.display_current_frame()
    
    def next_frame(self):
        """Navigate to next frame."""
        if self.current_frame_index < len(self.bad_frames) - 1:
            self.current_frame_index += 1
            self.display_current_frame()
    
    def save_annotations(self):
        """Save annotations to file."""
        if not self.annotations:
            messagebox.showwarning("Warning", "No annotations to save.")
            return
        
        file_path = filedialog.asksaveasfilename(
            title="Save annotations",
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        
        if not file_path:
            return
        
        try:
            # Create training format data
            training_data = []
            
            for image_path, bboxes in self.annotations.items():
                training_data.append({
                    'image_path': image_path,
                    'annotations': bboxes,
                    'num_faces': len(bboxes)
                })
            
            save_data = {
                'annotated_frames': training_data,
                'total_frames': len(training_data),
                'total_annotations': sum(len(bboxes) for bboxes in self.annotations.values())
            }
            
            with open(file_path, 'w') as f:
                json.dump(save_data, f, indent=2)
            
            messagebox.showinfo("Success", 
                              f"Saved {len(training_data)} annotated frames with "
                              f"{save_data['total_annotations']} annotations to {file_path}")
            
        except Exception as e:
            messagebox.showerror("Error", f"Error saving annotations: {e}")
    
    def run(self):
        """Start the annotation tool."""
        self.root.mainloop()

if __name__ == "__main__":
    annotator = ManualAnnotator()
    annotator.run()
