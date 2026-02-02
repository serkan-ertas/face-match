"""
Face Embedding Module using InsightFace
"""
import numpy as np
import cv2
from insightface.model_zoo import model_zoo


class FaceEmbedder:
    """Face embedding generation using InsightFace library"""
    
    def __init__(self, model_path, ctx_id=-1, input_size=(112, 112)):
        """
        Initialize the face embedder.
        
        Args:
            model_path: Path to embedding model (model.onnx)
            ctx_id: Context ID (-1 for CPU, 0+ for GPU)
            input_size: Model input size (width, height)
        """
        self.input_size = input_size
        
        # Load model using InsightFace model_zoo
        self.model = model_zoo.get_model(model_path)
        self.model.prepare(ctx_id=ctx_id)
    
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
