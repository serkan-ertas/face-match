"""
Face Detection Module using RetinaFace-R50
"""
import numpy as np
import cv2
import os


class FaceDetector:
    """RetinaFace-R50 face detector using InsightFace's RetinaFace class"""
    
    def __init__(self, model_path=None, ctx_id=-1, input_size=(640, 640), 
                 confidence_threshold=0.5, nms_threshold=0.4):
        """
        Initialize the RetinaFace-R50 detector.
        
        Args:
            model_path: Path to model file (R50-0000.params)
            ctx_id: Context ID (-1 for CPU, 0+ for GPU)
            input_size: Model input size (width, height)
            confidence_threshold: Minimum confidence for detection
            nms_threshold: NMS IoU threshold
        """
        self.input_size = input_size
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.model = None
        
        # Try to load RetinaFace model
        try:
            from insightface.model_zoo.retinaface import RetinaFace
            
            # Get model prefix from params file (remove -0000.params suffix)
            if model_path and os.path.exists(model_path):
                if model_path.endswith('.params'):
                    # Convert "models/R50-0000.params" to "models/R50"
                    model_prefix = model_path.rsplit('-', 1)[0]
                else:
                    model_prefix = model_path
                
                # Load RetinaFace with the model files
                self.model = RetinaFace(model_file=model_path)
                self.model.prepare(ctx_id=ctx_id, input_size=input_size, det_thresh=confidence_threshold)
                print(f"Loaded RetinaFace-R50 from {model_path}")
            else:
                raise FileNotFoundError(f"Model file not found: {model_path}")
                
        except Exception as e:
            print(f"Warning: Could not load RetinaFace-R50: {e}")
            print("Falling back to InsightFace FaceAnalysis...")
            
            # Fallback to FaceAnalysis
            try:
                from insightface.app import FaceAnalysis
                self.app = FaceAnalysis(
                    name='antelopev2',
                    allowed_modules=['detection'],
                    providers=['CPUExecutionProvider']
                )
                self.app.prepare(ctx_id=ctx_id, det_size=input_size, det_thresh=confidence_threshold)
                self.use_app = True
            except Exception as e2:
                print(f"Warning: Could not load FaceAnalysis: {e2}")
                self.use_app = False
                self.app = None
    
    def detect_faces(self, image):
        """
        Detect faces in an image.
        
        Args:
            image: BGR image (numpy array)
            
        Returns:
            List of dictionaries containing:
                - 'bbox': [x1, y1, x2, y2]
                - 'landmarks': [[x1,y1], [x2,y2], [x3,y3], [x4,y4], [x5,y5]]
                  (left eye, right eye, nose, left mouth, right mouth)
                - 'confidence': detection confidence score
        """
        if image is None:
            return []
        
        # Use RetinaFace model if loaded
        if self.model is not None:
            bboxes, landmarks = self.model.detect(image, max_num=0, metric='default')
            
            results = []
            if bboxes is None or len(bboxes) == 0:
                return results
                
            for i in range(len(bboxes)):
                bbox = bboxes[i]
                confidence = float(bbox[4])
                
                if confidence < self.confidence_threshold:
                    continue
                
                # Convert bbox to int list
                bbox_coords = [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])]
                
                # Clip to image boundaries
                bbox_coords[0] = max(0, bbox_coords[0])
                bbox_coords[1] = max(0, bbox_coords[1])
                bbox_coords[2] = min(image.shape[1], bbox_coords[2])
                bbox_coords[3] = min(image.shape[0], bbox_coords[3])
                
                # Get landmarks if available
                kps = landmarks[i] if landmarks is not None and i < len(landmarks) else None
                landmark_list = kps.tolist() if kps is not None else None
                
                results.append({
                    'bbox': bbox_coords,
                    'landmarks': landmark_list,
                    'confidence': confidence
                })
            
            return results
        
        # Fallback to FaceAnalysis
        elif hasattr(self, 'use_app') and self.use_app and self.app is not None:
            faces = self.app.get(image)
            
            results = []
            for face in faces:
                if face.det_score < self.confidence_threshold:
                    continue
                
                bbox = face.bbox.astype(int).tolist()
                bbox[0] = max(0, bbox[0])
                bbox[1] = max(0, bbox[1])
                bbox[2] = min(image.shape[1], bbox[2])
                bbox[3] = min(image.shape[0], bbox[3])
                
                landmarks = face.kps.tolist() if face.kps is not None else None
                
                results.append({
                    'bbox': bbox,
                    'landmarks': landmarks,
                    'confidence': float(face.det_score)
                })
            
            return results
        
        # Last resort: OpenCV Haar cascade
        else:
            return self._detect_with_opencv(image)
    
    def _detect_with_opencv(self, image):
        """Fallback face detection using OpenCV Haar cascade"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        face_cascade = cv2.CascadeClassifier(cascade_path)
        
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        results = []
        for (x, y, w, h) in faces:
            results.append({
                'bbox': [int(x), int(y), int(x + w), int(y + h)],
                'landmarks': None,
                'confidence': 1.0
            })
        
        return results
    
    def extract_face(self, image, bbox, expansion_percentage=0.0):
        """
        Extract a face region with optional expansion.
        
        Args:
            image: BGR image (numpy array)
            bbox: [x1, y1, x2, y2] bounding box
            expansion_percentage: Percentage to expand bbox (e.g., 0.2 for 20%)
            
        Returns:
            Cropped face image
        """
        x1, y1, x2, y2 = bbox
        w = x2 - x1
        h = y2 - y1
        
        if expansion_percentage > 0:
            x1 = int(x1 - (w * expansion_percentage / 2))
            y1 = int(y1 - (h * expansion_percentage / 2))
            x2 = int(x2 + (w * expansion_percentage / 2))
            y2 = int(y2 + (h * expansion_percentage / 2))
        
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(image.shape[1], x2)
        y2 = min(image.shape[0], y2)
        
        return image[y1:y2, x1:x2].copy()
