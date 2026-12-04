"""
Face Embedding Module (InsightFace ArcFace, ONNX)
"""
import numpy as np
import cv2

from .model_store import local_onnx, find_pack_file, load_onnx_model


class FaceEmbedder:
    """
    Face embedding generation with an InsightFace ArcFace ONNX model.

    Uses the model from config.json if it exists, otherwise the R100 Glint360K
    model (glintr100.onnx) from the antelopev2 pack.
    """

    DEFAULT_PACK_MODEL = 'glintr100.onnx'

    def __init__(self, model_path=None, ctx_id=-1, input_size=(112, 112), download=True):
        """
        Initialize the face embedder.

        Args:
            model_path: Optional path to an ONNX recognition model
            ctx_id: Context ID (-1 for CPU, 0+ for GPU)
            input_size: Model input size (width, height)
            download: Allow downloading the antelopev2 pack if needed
        """
        self.input_size = tuple(input_size)

        path = local_onnx(model_path) or find_pack_file(self.DEFAULT_PACK_MODEL, download)
        if path is None:
            raise FileNotFoundError(
                f"No recognition model found (looked for {model_path} and "
                f"{self.DEFAULT_PACK_MODEL} in the antelopev2 pack)"
            )

        self.model = load_onnx_model(path)
        if not hasattr(self.model, 'get_feat'):
            raise RuntimeError(f"{path} is not a face recognition model")
        self.model.prepare(ctx_id=ctx_id)
        self.model_name = path
        print(f"Loaded recognition model: {path}")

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

        embedding = self.model.get_feat(aligned_face).flatten()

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

    @staticmethod
    def compute_similarity(embedding1, embedding2):
        """
        Compute cosine similarity between two embeddings.

        Args:
            embedding1: First embedding vector (normalized)
            embedding2: Second embedding vector (normalized)

        Returns:
            Similarity score (-1 to 1, higher = more similar)
        """
        similarity = np.dot(embedding1, embedding2)
        return float(np.clip(similarity, -1.0, 1.0))

    @property
    def embedding_size(self):
        """Return the embedding dimension (512 for ArcFace models)."""
        return 512
