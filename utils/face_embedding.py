"""
Face Embedding Module using InsightFace
"""
import numpy as np
import cv2
from insightface.model_zoo import model_zoo


class FaceEmbedder:
    """Face embedding generation using InsightFace library"""
    
    def __init__(self, model_path=None, ctx_id=-1, input_size=(112, 112)):
        """
        Initialize the face embedder.
        
        Args:
            model_path: Path to embedding model (model.onnx) - optional, ignored when using auto-download
            ctx_id: Context ID (-1 for CPU, 0+ for GPU)
            input_size: Model input size (width, height)
        """
        self.input_size = input_size
        
        # ----- OLD CODE: Load model from file -----
        # Load model using InsightFace model_zoo from local file
        # self.model = model_zoo.get_model(model_path)
        # self.model.prepare(ctx_id=ctx_id)
        # ----- END OLD CODE -----
        
        # NEW CODE: Automatically download R100 Glint360K model
        # Using 'antelopev2' model pack which contains the actual R100 Glint360K recognition model
        # Note: 'buffalo_l' only has w600k_r50, NOT R100 Glint360K
        from insightface.app import FaceAnalysis
        import os
        
        # Get InsightFace models directory
        home = os.path.expanduser('~')
        models_dir = os.path.join(home, '.insightface', 'models')
        
        # Try to load the recognition model directly using model name
        # The 'antelopev2' pack includes the actual R100 Glint360K (glintr100.onnx)
        try:
            # First, try to get the glintr100 model directly if it exists
            model_name = 'glintr100'
            self.model = model_zoo.get_model(model_name)
            self.model.prepare(ctx_id=ctx_id)
            print(f"Loaded recognition model: {model_name}")
        except Exception as e:
            print(f"Could not load {model_name} directly, falling back to antelopev2 pack...")
            # Use FaceAnalysis to download the antelopev2 model pack (contains actual R100 Glint360K)
            # This will download automatically if not present
            app = FaceAnalysis(name='antelopev2', providers=['CPUExecutionProvider'])
            app.prepare(ctx_id=ctx_id)
            
            # Get the recognition model from the loaded models
            for model in app.models.values():
                if hasattr(model, 'get_feat'):
                    self.model = model
                    print("Loaded R100 Glint360K recognition model from antelopev2 pack")
                    break
            else:
                raise RuntimeError("Could not find recognition model in antelopev2 pack")
    
    def get_embedding(self, aligned_face):
        """
        Generate face embedding from aligned face.
        
        Args:
            aligned_face: Aligned BGR face image (112x112 recommended)
            
        Returns:
            L2-normalized embedding vector
        """
        if aligned_face is None or aligned_face.size == 0:
            return None
        
        # Resize if necessary
        if aligned_face.shape[:2] != (self.input_size[1], self.input_size[0]):
            aligned_face = cv2.resize(aligned_face, self.input_size)
        
        # Get embedding using InsightFace model
        embedding = self.model.get_feat(aligned_face)
        
        # Flatten if necessary
        embedding = embedding.flatten()
        
        # L2 normalize
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        
        return embedding.astype(np.float32)
    
    def get_embeddings_batch(self, aligned_faces):
        """
        Generate embeddings for a batch of aligned faces.
        
        Args:
            aligned_faces: List of aligned BGR face images
            
        Returns:
            List of L2-normalized embedding vectors
        """
        embeddings = []
        for face in aligned_faces:
            emb = self.get_embedding(face)
            if emb is not None:
                embeddings.append(emb)
        return embeddings
    
    def compute_similarity(self, embedding1, embedding2):
        """
        Compute cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding vector (normalized)
            embedding2: Second embedding vector (normalized)
            
        Returns:
            Similarity score (0 to 1, higher = more similar)
        """
        similarity = np.dot(embedding1, embedding2)
        return float(np.clip(similarity, -1.0, 1.0))
    
    @property
    def embedding_size(self):
        """Return the embedding dimension (typically 512)."""
        return 512
