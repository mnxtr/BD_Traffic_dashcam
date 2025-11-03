"""
Real-time traffic symbol prediction using trained model
Supports both video files and live camera feed
"""

import cv2
import numpy as np
import time
from model import TrafficSymbolModel
from preprocessing import ImagePreprocessor
from config import INFERENCE_CONFIG, DATA_CONFIG


class RealTimePredictor:
    """
    Real-time traffic symbol prediction from video or camera feed
    """
    
    def __init__(self, model_path, class_names_path=None):
        """
        Initialize the real-time predictor
        
        Args:
            model_path: Path to trained model file
            class_names_path: Path to file containing class names
        """
        self.model = TrafficSymbolModel()
        self.model.load_model(model_path)
        self.preprocessor = ImagePreprocessor()
        self.class_names = self._load_class_names(class_names_path)
        self.confidence_threshold = INFERENCE_CONFIG['confidence_threshold']
        self.frame_skip = INFERENCE_CONFIG['frame_skip']
        self.display_fps = INFERENCE_CONFIG['display_fps']
        
    def _load_class_names(self, class_names_path):
        """
        Load class names from file
        
        Args:
            class_names_path: Path to class names file
            
        Returns:
            List of class names
        """
        if class_names_path:
            try:
                with open(class_names_path, 'r') as f:
                    return [line.strip() for line in f.readlines()]
            except FileNotFoundError:
                print(f"Class names file not found: {class_names_path}")
        
        # Default class names (GTSRB dataset)
        return [f"Class_{i}" for i in range(43)]
    
    def predict_frame(self, frame):
        """
        Predict traffic symbols in a single frame
        
        Args:
            frame: Input frame (BGR format from OpenCV)
            
        Returns:
            List of predictions [(bbox, class_name, confidence), ...]
        """
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Detect regions of interest
        bounding_boxes = self.preprocessor.detect_roi(rgb_frame)
        
        predictions = []
        for bbox in bounding_boxes:
            # Extract and preprocess ROI
            roi = self.preprocessor.extract_roi(rgb_frame, bbox)
            
            # Predict
            class_idx, confidence = self.model.predict(roi)
            
            # Filter by confidence threshold
            if confidence >= self.confidence_threshold:
                class_name = self.class_names[class_idx]
                predictions.append((bbox, class_name, confidence))
        
        return predictions
    
    def draw_predictions(self, frame, predictions):
        """
        Draw bounding boxes and labels on frame
        
        Args:
            frame: Input frame
            predictions: List of predictions from predict_frame()
            
        Returns:
            Frame with drawn predictions
        """
        overlay_color = INFERENCE_CONFIG['overlay_color']
        
        for bbox, class_name, confidence in predictions:
            x, y, w, h = bbox
            
            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), overlay_color, 2)
            
            # Prepare label text
            label = f"{class_name}: {confidence:.2f}"
            
            # Get text size for background rectangle
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            
            # Draw background rectangle for text
            cv2.rectangle(
                frame,
                (x, y - text_height - baseline - 5),
                (x + text_width, y),
                overlay_color,
                -1
            )
            
            # Draw text
            cv2.putText(
                frame,
                label,
                (x, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2
            )
        
        return frame
    
    def process_video(self, video_source=0, output_path=None):
        """
        Process video from file or camera for real-time prediction
        
        Args:
            video_source: Video file path or camera index (0 for default camera)
            output_path: Optional path to save output video
        """
        # Open video source
        cap = cv2.VideoCapture(video_source)
        
        if not cap.isOpened():
            print(f"Error: Cannot open video source {video_source}")
            return
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"Video properties: {width}x{height} @ {fps} FPS")
        
        # Setup video writer if output path is provided
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        start_time = time.time()
        
        print("Processing video... Press 'q' to quit")
        
        try:
            while True:
                ret, frame = cap.read()
                
                if not ret:
                    break
                
                frame_count += 1
                
                # Process every nth frame for performance
                if frame_count % self.frame_skip == 0:
                    # Predict traffic symbols
                    predictions = self.predict_frame(frame)
                    
                    # Draw predictions on frame
                    frame = self.draw_predictions(frame, predictions)
                
                # Calculate and display FPS
                if self.display_fps:
                    elapsed_time = time.time() - start_time
                    current_fps = frame_count / elapsed_time if elapsed_time > 0 else 0
                    cv2.putText(
                        frame,
                        f"FPS: {current_fps:.1f}",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2
                    )
                
                # Write frame to output video
                if writer:
                    writer.write(frame)
                
                # Display frame
                cv2.imshow('Traffic Symbol Detection', frame)
                
                # Check for quit command
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        finally:
            # Cleanup
            cap.release()
            if writer:
                writer.release()
            cv2.destroyAllWindows()
            
            print(f"\nProcessed {frame_count} frames")
            elapsed_time = time.time() - start_time
            print(f"Average FPS: {frame_count / elapsed_time:.2f}")
    
    def predict_image(self, image_path):
        """
        Predict traffic symbols in a single image
        
        Args:
            image_path: Path to image file
            
        Returns:
            Frame with predictions drawn
        """
        # Load image
        frame = cv2.imread(image_path)
        
        if frame is None:
            print(f"Error: Cannot load image {image_path}")
            return None
        
        # Predict
        predictions = self.predict_frame(frame)
        
        # Draw predictions
        result = self.draw_predictions(frame, predictions)
        
        # Print predictions
        print(f"\nDetected {len(predictions)} traffic symbol(s):")
        for bbox, class_name, confidence in predictions:
            print(f"  - {class_name} (confidence: {confidence:.2f})")
        
        return result


def main():
    """
    Main function for command-line usage
    """
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Real-time traffic symbol prediction'
    )
    parser.add_argument(
        '--model',
        type=str,
        default=DATA_CONFIG['model_save_path'],
        help='Path to trained model file'
    )
    parser.add_argument(
        '--source',
        type=str,
        default='0',
        help='Video source (camera index or video file path)'
    )
    parser.add_argument(
        '--image',
        type=str,
        help='Path to single image for prediction'
    )
    parser.add_argument(
        '--output',
        type=str,
        help='Path to save output video'
    )
    parser.add_argument(
        '--confidence',
        type=float,
        default=INFERENCE_CONFIG['confidence_threshold'],
        help='Confidence threshold for predictions'
    )
    
    args = parser.parse_args()
    
    # Initialize predictor
    predictor = RealTimePredictor(
        model_path=args.model,
        class_names_path=DATA_CONFIG.get('class_names_path')
    )
    predictor.confidence_threshold = args.confidence
    
    # Process image or video
    if args.image:
        result = predictor.predict_image(args.image)
        if result is not None:
            cv2.imshow('Prediction', result)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    else:
        # Convert source to int if it's a number (camera index)
        try:
            source = int(args.source)
        except ValueError:
            source = args.source
        
        predictor.process_video(source, args.output)


if __name__ == "__main__":
    main()
