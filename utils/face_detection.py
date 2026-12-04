"""
Face Detection Module (InsightFace RetinaFace / SCRFD, ONNX)
"""
import cv2

from .model_store import local_onnx, find_pack_file, load_onnx_model


class FaceDetector:
    """
    Face detector backed by an InsightFace ONNX detection model.

    Uses the model from config.json if it exists, otherwise the SCRFD-10G
    detector from the antelopev2 pack. Falls back to an OpenCV Haar cascade
    if no InsightFace model can be loaded.
    """

    DEFAULT_PACK_MODEL = 'scrfd_10g_bnkps.onnx'

    def __init__(self, model_path=None, ctx_id=-1, input_size=(640, 640),
                 confidence_threshold=0.5, nms_threshold=0.4, download=True):
        """
        Initialize the detector.

        Args:
            model_path: Optional path to an ONNX detection model (RetinaFace or SCRFD)
            ctx_id: Context ID (-1 for CPU, 0+ for GPU)
            input_size: Model input size (width, height)
            confidence_threshold: Minimum confidence for detection
            nms_threshold: NMS IoU threshold
            download: Allow downloading the antelopev2 pack if needed
        """
        self.input_size = tuple(input_size)
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.model = None
        self.model_name = 'opencv-haar'
        self._haar = None

        try:
            path = local_onnx(model_path) or find_pack_file(self.DEFAULT_PACK_MODEL, download)
            if path is None:
                raise FileNotFoundError("No detection model available")

            self.model = load_onnx_model(path)
            self.model.prepare(ctx_id=ctx_id, input_size=self.input_size,
                               det_thresh=confidence_threshold, nms_thresh=nms_threshold)
            self.model_name = path
            print(f"Loaded detection model: {path}")
        except Exception as e:
            self.model = None
            # OpenCV 5 moved Haar cascades out of the main package
            if not hasattr(cv2, 'CascadeClassifier'):
                raise RuntimeError(f"Could not load face detection model: {e}") from e
            print(f"Warning: Could not load InsightFace detector ({e}). "
                  "Falling back to OpenCV Haar cascade (lower accuracy, no landmarks).")

    def detect_faces(self, image):
        """
        Detect faces in an image.

        Args:
            image: BGR image (numpy array)

        Returns:
            List of dictionaries containing:
                - 'bbox': [x1, y1, x2, y2]
                - 'landmarks': [[x1,y1], ..., [x5,y5]] or None
                  (left eye, right eye, nose, left mouth, right mouth)
                - 'confidence': detection confidence score
        """
        if image is None:
            return []

        if self.model is None:
            return self._detect_with_opencv(image)

        bboxes, landmarks = self.model.detect(image, max_num=0, metric='default')
        if bboxes is None or len(bboxes) == 0:
            return []

        h, w = image.shape[:2]
        results = []
        for i, bbox in enumerate(bboxes):
            confidence = float(bbox[4])
            if confidence < self.confidence_threshold:
                continue

            bbox_coords = [
                max(0, int(bbox[0])),
                max(0, int(bbox[1])),
                min(w, int(bbox[2])),
                min(h, int(bbox[3])),
            ]

            kps = landmarks[i] if landmarks is not None and i < len(landmarks) else None

            results.append({
                'bbox': bbox_coords,
                'landmarks': kps.tolist() if kps is not None else None,
                'confidence': confidence
            })

        return results

    def _detect_with_opencv(self, image):
        """Fallback face detection using OpenCV Haar cascade"""
        if self._haar is None:
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            self._haar = cv2.CascadeClassifier(cascade_path)

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self._haar.detectMultiScale(gray, 1.1, 4)

        return [{
            'bbox': [int(x), int(y), int(x + w), int(y + h)],
            'landmarks': None,
            'confidence': 1.0
        } for (x, y, w, h) in faces]

    @staticmethod
    def extract_face(image, bbox, expansion_percentage=0.0):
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
