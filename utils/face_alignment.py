"""
Face Alignment Module using InsightFace
"""
import numpy as np
import cv2
from insightface.model_zoo import model_zoo
from insightface.utils import face_align


class FaceAligner:
    """Face Alignment using InsightFace library"""
    
    def __init__(self, model_path=None, output_size=(112, 112)):
        """
        Initialize the face aligner.
        
        Args:
            model_path: Path to alignment model (optional, uses InsightFace default)
            output_size: Output aligned face size (width, height)
        """
        self.output_size = output_size
        self.model_path = model_path
        
        # Load alignment model if path provided
        if model_path:
            try:
                self.model = model_zoo.get_model(model_path)
                # Use CPU only to avoid CUDA warning
                self.model.prepare(ctx_id=-1, providers=['CPUExecutionProvider'])
            except Exception as e:
                print(f"Warning: Could not load alignment model: {e}")
                self.model = None
        else:
            self.model = None
        
    def align_face(self, image, landmarks=None, bbox=None):
        """
        Align a face using landmarks.
        
        Args:
            image: Full BGR image
            landmarks: 5-point landmarks from detection [[x,y], ...]
            bbox: Optional bounding box [x1, y1, x2, y2]
            
        Returns:
            Aligned face image of size output_size
        """
        if landmarks is not None and len(landmarks) == 5:
            # Use InsightFace's face_align utility with 5-point landmarks
            landmarks_np = np.array(landmarks, dtype=np.float32)
            aligned = face_align.norm_crop(image, landmarks_np, image_size=self.output_size[0])
            return aligned
        elif bbox is not None:
            # Fallback: simple crop and resize
            x1, y1, x2, y2 = [int(v) for v in bbox]
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(image.shape[1], x2)
            y2 = min(image.shape[0], y2)
            face = image[y1:y2, x1:x2]
            if face.size == 0:
                return None
            return cv2.resize(face, self.output_size)
        else:
            # Just resize the whole image
            return cv2.resize(image, self.output_size)
    
    def align_face_from_detection(self, image, detection, expansion_percentage=0.0):
        """
        Align a face using detection results.
        
        Args:
            image: Full BGR image
            detection: Detection dict with 'bbox' and 'landmarks'
            expansion_percentage: Percentage to expand bbox (for cropping fallback)
            
        Returns:
            Aligned face image
        """
        landmarks = detection.get('landmarks')
        bbox = detection.get('bbox')
        
        # If we have landmarks, use them for alignment (expansion not needed)
        if landmarks is not None and len(landmarks) == 5:
            return self.align_face(image, landmarks=landmarks)
        
        # Otherwise use bbox with expansion
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            if expansion_percentage > 0:
                w = x2 - x1
                h = y2 - y1
                x1 = int(x1 - (w * expansion_percentage / 2))
                y1 = int(y1 - (h * expansion_percentage / 2))
                x2 = int(x2 + (w * expansion_percentage / 2))
                y2 = int(y2 + (h * expansion_percentage / 2))
            return self.align_face(image, bbox=[x1, y1, x2, y2])
        
        return None
