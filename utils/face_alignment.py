"""
Face Alignment Module

Aligns faces with a similarity transform from the 5 landmarks returned by the
detector to the standard ArcFace template (the same alignment the recognition
models were trained with).
"""
import numpy as np
import cv2
from insightface.utils import face_align


class FaceAligner:
    """Face alignment using InsightFace's 5-point norm_crop"""

    def __init__(self, output_size=(112, 112)):
        """
        Initialize the face aligner.

        Args:
            output_size: Output aligned face size (width, height)
        """
        self.output_size = tuple(output_size)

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
            landmarks_np = np.array(landmarks, dtype=np.float32)
            return face_align.norm_crop(image, landmarks_np, image_size=self.output_size[0])

        if bbox is not None:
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

        # Just resize the whole image
        return cv2.resize(image, self.output_size)

    def align_face_from_detection(self, image, detection, expansion_percentage=0.0):
        """
        Align a face using detection results.

        Args:
            image: Full BGR image
            detection: Detection dict with 'bbox' and 'landmarks'
            expansion_percentage: Percentage to expand bbox (only used without landmarks)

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
