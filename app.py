"""
Face Recognition Web Service - Main Flask Application
"""
import warnings
# Suppress CUDA provider warning from onnxruntime (InsightFace uses CUDA by default but we're CPU-only)
warnings.filterwarnings('ignore', message='.*CUDAExecutionProvider.*')
# Suppress FutureWarning about deprecated estimate method in scikit-image
warnings.filterwarnings('ignore', category=FutureWarning, module='insightface')

import io
import os
import json
import uuid
import threading
import cv2
import numpy as np
from PIL import Image, ImageOps
from flask import Flask, Response, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

# Import utility modules
from utils.face_detection import FaceDetector
from utils.face_alignment import FaceAligner
from utils.face_embedding import FaceEmbedder
from utils.database_manager import DatabaseManager


# Paths in config.json are relative to the project folder, not the current directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def project_path(path):
    """Resolve a config path relative to the project folder."""
    if path is None:
        return None
    return path if os.path.isabs(path) else os.path.join(BASE_DIR, path)


# Initialize Flask app
app = Flask(__name__)

# Load configuration
CONFIG_PATH = project_path('config.json')
with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
    config = json.load(f)

# Configure upload folder
UPLOAD_FOLDER = project_path(config['upload_folder'])
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Reject request bodies larger than this (handled by the 413 error handler)
MAX_UPLOAD_MB = config.get('max_upload_mb', 50)
app.config['MAX_CONTENT_LENGTH'] = MAX_UPLOAD_MB * 1024 * 1024

# Allowed file extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}


def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def decode_image(data):
    """
    Decode image bytes into a BGR numpy array.

    OpenCV is used first; Pillow is the fallback for formats OpenCV
    cannot read (e.g. GIF on some builds).

    Returns:
        BGR image or None if the data is not a readable image
    """
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is not None:
        return image

    try:
        with Image.open(io.BytesIO(data)) as pil_image:
            pil_image = ImageOps.exif_transpose(pil_image).convert('RGB')
            return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


# Initialize models (lazy loading for faster startup).
# The lock makes sure concurrent first requests don't load the same model twice.
_models = {}
_models_lock = threading.Lock()


def _get_or_create(name, factory):
    instance = _models.get(name)
    if instance is None:
        with _models_lock:
            instance = _models.get(name)
            if instance is None:
                instance = factory()
                _models[name] = instance
    return instance


def get_face_detector():
    """Lazy load face detector."""
    return _get_or_create('detector', lambda: FaceDetector(
        model_path=project_path(config['model_paths'].get('detection_model')),
        input_size=tuple(config['detection']['input_size']),
        confidence_threshold=config['detection']['confidence_threshold'],
        nms_threshold=config['detection']['nms_threshold']
    ))


def get_face_aligner():
    """Lazy load face aligner."""
    return _get_or_create('aligner', lambda: FaceAligner(
        output_size=tuple(config['embedding']['input_size'])
    ))


def get_face_embedder():
    """Lazy load face embedder."""
    return _get_or_create('embedder', lambda: FaceEmbedder(
        model_path=project_path(config['model_paths'].get('embedding_model')),
        input_size=tuple(config['embedding']['input_size'])
    ))


def get_db_manager():
    """Lazy load database manager."""
    return _get_or_create('db', lambda: DatabaseManager(
        faiss_index_path=project_path(config['faiss_index_path']),
        metadata_path=project_path(config['metadata_path'])
    ))


def process_image_pipeline(image):
    """
    Full face processing pipeline.
    
    Args:
        image: BGR image (numpy array)
        
    Returns:
        List of dictionaries with:
            - bbox: [x1, y1, x2, y2]
            - aligned_face: aligned face image
            - embedding: 512D embedding vector
            - confidence: detection confidence
    """
    detector = get_face_detector()
    aligner = get_face_aligner()
    embedder = get_face_embedder()
    
    results = []
    expansion = config['face_expansion_percentage']
    
    # Step 1: Detect faces
    detections = detector.detect_faces(image)
    
    for detection in detections:
        # Step 2 & 3: Extract and align face
        aligned_face = aligner.align_face_from_detection(
            image, detection, expansion_percentage=expansion
        )
        
        if aligned_face is None or aligned_face.size == 0:
            continue
        
        # Step 4: Generate embedding
        embedding = embedder.get_embedding(aligned_face)
        
        if embedding is None:
            continue
        
        results.append({
            'bbox': detection['bbox'],
            'aligned_face': aligned_face,
            'embedding': embedding,
            'confidence': detection['confidence']
        })
    
    return results


# ============ Routes ============

@app.route('/')
def index():
    """Home page."""
    return render_template('index.html', 
                           brand_name=config.get('brand_name', 'FaceMatch'),
                           brand_logo=config.get('brand_logo'))


@app.route('/gallery')
def gallery():
    """Gallery page showing all stored images."""
    db = get_db_manager()
    images = db.get_all_images()
    return render_template('gallery.html', images=images,
                           brand_name=config.get('brand_name', 'FaceMatch'),
                           brand_logo=config.get('brand_logo'))


@app.route('/upload', methods=['POST'])
def upload_image():
    """
    Upload one or more images to store in the database.
    
    Returns:
        JSON response with success/error and face count
    """
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'No file provided'}), 400
    
    files = request.files.getlist('file')
    
    if not files or all(f.filename == '' for f in files):
        return jsonify({'success': False, 'error': 'No file selected'}), 400
    
    total_faces = 0
    processed_files = []
    errors = []
    
    for file in files:
        if file.filename == '':
            continue
            
        if not allowed_file(file.filename):
            errors.append(f"{file.filename}: Invalid file type")
            continue
        
        filepath = None
        try:
            # Read and process the image before anything is written to disk
            data = file.read()
            image = decode_image(data)
            if image is None:
                errors.append(f"{file.filename}: Could not read image")
                continue
            
            results = process_image_pipeline(image)
            
            if not results:
                errors.append(f"{file.filename}: No faces detected")
                continue
            
            # Save file under a unique name
            ext = file.filename.rsplit('.', 1)[1].lower()
            filename = f"{uuid.uuid4().hex}.{ext}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            with open(filepath, 'wb') as f:
                f.write(data)
            
            # Store embeddings in database
            db = get_db_manager()
            embeddings = [r['embedding'] for r in results]
            bboxes = [r['bbox'] for r in results]
            
            db.add_embeddings(embeddings, filename, bboxes)
            
            total_faces += len(results)
            processed_files.append({
                'original': file.filename,
                'saved_as': filename,
                'faces': len(results)
            })
            
        except Exception as e:
            # Clean up on error
            if filepath and os.path.exists(filepath):
                os.remove(filepath)
            errors.append(f"{file.filename}: {str(e)}")
    
    if not processed_files:
        return jsonify({
            'success': False, 
            'error': 'No images processed successfully',
            'details': errors
        }), 400
    
    return jsonify({
        'success': True,
        'message': f'Processed {len(processed_files)} image(s) with {total_faces} face(s)',
        'files': processed_files,
        'total_faces': total_faces,
        'errors': errors if errors else None
    })


@app.route('/search', methods=['POST'])
def search_image():
    """
    Search for similar faces using an uploaded image.
    
    Returns:
        JSON response with matching images
    """
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'No file provided'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'success': False, 'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'success': False, 'error': 'Invalid file type'}), 400
    
    try:
        # Read image directly from upload (don't save to database)
        image = decode_image(file.read())
        
        if image is None:
            return jsonify({'success': False, 'error': 'Could not read image'}), 400
        
        # Process image to get embeddings
        results = process_image_pipeline(image)
        
        if not results:
            return jsonify({'success': False, 'error': 'No faces detected in query image'}), 400
        
        # Search for each face
        db = get_db_manager()
        threshold = config['similarity_threshold']
        max_results = config['max_results']
        
        # Best match per stored image, across all faces in the query image
        best_by_image = {}
        
        for i, result in enumerate(results):
            matches = db.search_similar(
                result['embedding'],
                k=max_results,
                threshold=threshold
            )
            
            for match in matches:
                current = best_by_image.get(match['image_filename'])
                if current is None or match['similarity'] > current['similarity']:
                    match['query_face'] = i + 1
                    best_by_image[match['image_filename']] = match
        
        # Sort by similarity
        all_matches = sorted(best_by_image.values(), key=lambda x: x['similarity'], reverse=True)
        
        return jsonify({
            'success': True,
            'query_faces': len(results),
            'matches': all_matches[:max_results]
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/delete/<filename>', methods=['DELETE'])
def delete_image(filename):
    """
    Delete an image and its embeddings from the database.
    
    Args:
        filename: Image filename to delete
        
    Returns:
        JSON response with success/error
    """
    try:
        db = get_db_manager()
        
        # Remove from database
        removed_count = db.remove_embeddings(filename)
        
        if removed_count == 0:
            return jsonify({'success': False, 'error': 'Image not found in database'}), 404
        
        # Remove file from disk
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(filename))
        if os.path.exists(filepath):
            os.remove(filepath)
        
        return jsonify({
            'success': True,
            'message': f'Deleted image with {removed_count} face(s)'
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/uploads/<filename>')
def serve_upload(filename):
    """Serve uploaded images."""
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/thumbnail/<filename>')
def serve_thumbnail(filename):
    """Serve thumbnail preview of uploaded images."""
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(filename))
    
    if not os.path.exists(filepath):
        return jsonify({'error': 'File not found'}), 404
    
    try:
        with Image.open(filepath) as img:
            # Fix EXIF orientation (prevents rotated thumbnails)
            img = ImageOps.exif_transpose(img)
            
            # Create thumbnail
            thumb_size = config.get('thumbnail_size', 200)
            img.thumbnail((thumb_size, thumb_size), Image.Resampling.LANCZOS)
            
            # Keep transparency as PNG, everything else becomes JPEG
            if img.mode == 'RGBA':
                img_format = 'PNG'
            else:
                img_format = 'JPEG'
                if img.mode != 'RGB':
                    img = img.convert('RGB')
            
            buffer = io.BytesIO()
            img.save(buffer, format=img_format, quality=85)
        
        response = Response(buffer.getvalue(), mimetype=f'image/{img_format.lower()}')
        # Uploaded files never change (unique names), so thumbnails can be cached
        response.cache_control.public = True
        response.cache_control.max_age = 86400
        return response
    except Exception:
        # Fallback to original image
        return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/stats')
def get_stats():
    """Get database statistics."""
    db = get_db_manager()
    stats = db.get_stats()
    return jsonify(stats)


# ============ Error Handlers ============

@app.errorhandler(413)
def too_large(e):
    return jsonify({'success': False, 'error': f'File too large. Maximum size is {MAX_UPLOAD_MB}MB.'}), 413


@app.errorhandler(500)
def internal_error(e):
    return jsonify({'success': False, 'error': 'Internal server error'}), 500


# ============ Main ============

if __name__ == '__main__':
    print("=" * 50)
    print("Face Recognition Web Service")
    print("=" * 50)
    print(f"Upload folder: {UPLOAD_FOLDER}")
    print(f"FAISS index: {project_path(config['faiss_index_path'])}")
    print(f"Metadata: {project_path(config['metadata_path'])}")
    print("=" * 50)
    
    # Pre-load models on startup (optional, remove for faster startup)
    # get_face_detector()
    # get_face_aligner()
    # get_face_embedder()
    # get_db_manager()
    
    # Local-only by default. Set FACEMATCH_HOST=0.0.0.0 to allow other devices on
    # the network. Never combine that with FACEMATCH_DEBUG=1: the debugger allows
    # running arbitrary code.
    host = os.environ.get('FACEMATCH_HOST', '127.0.0.1')
    port = int(os.environ.get('FACEMATCH_PORT', '5000'))
    debug = os.environ.get('FACEMATCH_DEBUG', '0') == '1'
    
    app.run(debug=debug, host=host, port=port)
