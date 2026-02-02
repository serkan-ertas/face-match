"""
Face Recognition Web Service - Main Flask Application
"""
import warnings
# Suppress CUDA provider warning from onnxruntime (InsightFace uses CUDA by default but we're CPU-only)
warnings.filterwarnings('ignore', message='.*CUDAExecutionProvider.*')
# Suppress FutureWarning about deprecated estimate method in scikit-image
warnings.filterwarnings('ignore', category=FutureWarning, module='insightface')

import os
import json
import uuid
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

# Import utility modules
from utils.face_detection import FaceDetector
from utils.face_alignment import FaceAligner
from utils.face_embedding import FaceEmbedder
from utils.database_manager import DatabaseManager


# Initialize Flask app
app = Flask(__name__)

# Load configuration
CONFIG_PATH = 'config.json'
with open(CONFIG_PATH, 'r') as f:
    config = json.load(f)

# Configure upload folder
UPLOAD_FOLDER = config['upload_folder']
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs('database', exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Allowed file extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}


def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# Initialize models (lazy loading for faster startup)
face_detector = None
face_aligner = None
face_embedder = None
db_manager = None


def get_face_detector():
    """Lazy load face detector."""
    global face_detector
    if face_detector is None:
        print("Loading RetinaFace-R50 detector...")
        face_detector = FaceDetector(
            model_path=config['model_paths']['detection_model'],
            input_size=tuple(config['detection']['input_size']),
            confidence_threshold=config['detection']['confidence_threshold'],
            nms_threshold=config['detection']['nms_threshold']
        )
        print("Face detector loaded.")
    return face_detector


def get_face_aligner():
    """Lazy load face aligner."""
    global face_aligner
    if face_aligner is None:
        print("Loading 1k3d68 alignment model...")
        face_aligner = FaceAligner(
            model_path=config['model_paths']['alignment_model'],
            output_size=tuple(config['embedding']['input_size'])
        )
        print("Face aligner loaded.")
    return face_aligner


def get_face_embedder():
    """Lazy load face embedder."""
    global face_embedder
    if face_embedder is None:
        print("Loading R100 embedding model...")
        face_embedder = FaceEmbedder(
            model_path=config['model_paths']['embedding_model'],
            input_size=tuple(config['embedding']['input_size'])
        )
        print("Face embedder loaded.")
    return face_embedder


def get_db_manager():
    """Lazy load database manager."""
    global db_manager
    if db_manager is None:
        print("Initializing database manager...")
        db_manager = DatabaseManager(
            faiss_index_path=config['faiss_index_path'],
            metadata_path=config['metadata_path']
        )
        print("Database manager initialized.")
    return db_manager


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
        
        try:
            # Generate unique filename
            ext = file.filename.rsplit('.', 1)[1].lower()
            filename = f"{uuid.uuid4().hex}.{ext}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            
            # Save file
            file.save(filepath)
            
            # Read image
            image = cv2.imread(filepath)
            if image is None:
                os.remove(filepath)
                errors.append(f"{file.filename}: Could not read image")
                continue
            
            # Process image
            results = process_image_pipeline(image)
            
            if not results:
                os.remove(filepath)
                errors.append(f"{file.filename}: No faces detected")
                continue
            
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
            if 'filepath' in locals() and os.path.exists(filepath):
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
        file_bytes = np.frombuffer(file.read(), np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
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
        
        all_matches = []
        seen_images = set()
        
        for i, result in enumerate(results):
            matches = db.search_similar(
                result['embedding'],
                k=max_results,
                threshold=threshold
            )
            
            for match in matches:
                # Deduplicate by image
                if match['image_filename'] not in seen_images:
                    seen_images.add(match['image_filename'])
                    match['query_face'] = i + 1
                    all_matches.append(match)
        
        # Sort by similarity
        all_matches.sort(key=lambda x: x['similarity'], reverse=True)
        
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
    import io
    from PIL import Image, ImageOps
    
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(filename))
    
    if not os.path.exists(filepath):
        return jsonify({'error': 'File not found'}), 404
    
    try:
        # Open image
        img = Image.open(filepath)
        
        # Fix EXIF orientation (prevents rotated thumbnails)
        img = ImageOps.exif_transpose(img)
        
        # Create thumbnail
        thumb_size = config.get('thumbnail_size', 200)
        img.thumbnail((thumb_size, thumb_size), Image.Resampling.LANCZOS)
        
        # Save to bytes buffer
        buffer = io.BytesIO()
        img_format = 'JPEG' if img.mode == 'RGB' else 'PNG'
        if img.mode == 'RGBA':
            img_format = 'PNG'
        elif img.mode != 'RGB':
            img = img.convert('RGB')
            img_format = 'JPEG'
        
        img.save(buffer, format=img_format, quality=85)
        buffer.seek(0)
        
        from flask import Response
        return Response(buffer.getvalue(), mimetype=f'image/{img_format.lower()}')
    except Exception as e:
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
    return jsonify({'success': False, 'error': 'File too large. Maximum size is 50MB.'}), 413


@app.errorhandler(500)
def internal_error(e):
    return jsonify({'success': False, 'error': 'Internal server error'}), 500


# ============ Main ============

if __name__ == '__main__':
    print("=" * 50)
    print("Face Recognition Web Service")
    print("=" * 50)
    print(f"Upload folder: {UPLOAD_FOLDER}")
    print(f"FAISS index: {config['faiss_index_path']}")
    print(f"Metadata: {config['metadata_path']}")
    print("=" * 50)
    
    # Pre-load models on startup (optional, remove for faster startup)
    # get_face_detector()
    # get_face_aligner()
    # get_face_embedder()
    # get_db_manager()
    
    app.run(debug=True, host='0.0.0.0', port=5000)
