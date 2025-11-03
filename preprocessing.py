"""
Data preprocessing utilities for traffic symbol recognition
"""

import cv2
import numpy as np
from PIL import Image
from config import PREPROCESSING_CONFIG


class ImagePreprocessor:
    """
    Handles image preprocessing for traffic symbol detection and classification
    """
    
    def __init__(self, target_size=None, normalize=None):
        """
        Initialize the preprocessor
        
        Args:
            target_size: Tuple of (height, width) for resizing
            normalize: Whether to normalize pixel values to [0, 1]. 
                      If None, uses value from config.
        """
        self.target_size = target_size or PREPROCESSING_CONFIG['image_size']
        self.normalize = PREPROCESSING_CONFIG['normalization'] if normalize is None else normalize
    
    def preprocess_image(self, image):
        """
        Preprocess a single image for model input
        
        Args:
            image: Input image (numpy array or PIL Image)
            
        Returns:
            Preprocessed image as numpy array
        """
        # Convert PIL Image to numpy array if needed
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        # Resize image (cv2.resize expects (width, height))
        if image.shape[:2] != self.target_size:
            image = cv2.resize(image, (self.target_size[1], self.target_size[0]))
        
        # Convert grayscale to RGB if needed
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        # Normalize pixel values
        if self.normalize:
            image = image.astype(np.float32) / 255.0
        
        return image
    
    def preprocess_batch(self, images):
        """
        Preprocess a batch of images
        
        Args:
            images: List or array of images
            
        Returns:
            Numpy array of preprocessed images
        """
        preprocessed = []
        for img in images:
            preprocessed.append(self.preprocess_image(img))
        
        return np.array(preprocessed)
    
    def enhance_contrast(self, image):
        """
        Enhance image contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization)
        
        Args:
            image: Input image
            
        Returns:
            Contrast-enhanced image
        """
        if len(image.shape) == 3:
            # Convert to LAB color space
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            
            # Apply CLAHE to L channel
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            
            # Merge channels and convert back to RGB
            lab = cv2.merge([l, a, b])
            enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        else:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(image)
        
        return enhanced
    
    def detect_roi(self, image):
        """
        Detect region of interest (potential traffic signs) in image
        Uses color-based and shape-based detection
        
        Args:
            image: Input image
            
        Returns:
            List of bounding boxes [(x, y, w, h), ...]
        """
        # Convert to HSV for better color detection
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        
        # Define color ranges for red (traffic signs are often red)
        lower_red1 = np.array([0, 100, 100])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([160, 100, 100])
        upper_red2 = np.array([180, 255, 255])
        
        # Create masks for red regions
        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        red_mask = cv2.bitwise_or(mask1, mask2)
        
        # Blue mask (for informational signs)
        lower_blue = np.array([100, 100, 100])
        upper_blue = np.array([130, 255, 255])
        blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)
        
        # Combine masks
        combined_mask = cv2.bitwise_or(red_mask, blue_mask)
        
        # Morphological operations to clean up the mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, 
                                       cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter contours by area and aspect ratio
        bounding_boxes = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 400:  # Minimum area threshold
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = float(w) / h if h > 0 else 0
                
                # Traffic signs are roughly square or circular
                if 0.6 < aspect_ratio < 1.4:
                    bounding_boxes.append((x, y, w, h))
        
        return bounding_boxes
    
    def extract_roi(self, image, bbox):
        """
        Extract region of interest from image
        
        Args:
            image: Input image
            bbox: Bounding box tuple (x, y, w, h)
            
        Returns:
            Cropped and preprocessed ROI
        """
        x, y, w, h = bbox
        roi = image[y:y+h, x:x+w]
        return self.preprocess_image(roi)


def load_and_preprocess_dataset(data_path, labels_path=None):
    """
    Load and preprocess a dataset of traffic signs
    
    Args:
        data_path: Path to dataset directory
        labels_path: Path to labels file (optional)
        
    Returns:
        Tuple of (images, labels) as numpy arrays
    """
    preprocessor = ImagePreprocessor()
    
    # This is a placeholder - actual implementation would depend on dataset format
    # Common datasets: GTSRB (German Traffic Sign Recognition Benchmark)
    
    print(f"Loading dataset from {data_path}")
    print("Note: Implement specific dataset loading logic based on your dataset format")
    
    return None, None


if __name__ == "__main__":
    # Example usage
    print("Image Preprocessing Utilities")
    print("=" * 50)
    
    preprocessor = ImagePreprocessor()
    print(f"Target size: {preprocessor.target_size}")
    print(f"Normalization: {preprocessor.normalize}")
    
    # Create a dummy image for testing
    dummy_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    processed = preprocessor.preprocess_image(dummy_image)
    
    print(f"\nOriginal shape: {dummy_image.shape}")
    print(f"Processed shape: {processed.shape}")
    print(f"Processed value range: [{processed.min():.2f}, {processed.max():.2f}]")
