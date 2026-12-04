"""
Database Manager Module for FAISS Index and Metadata
"""
import os
import json
import numpy as np
import faiss
from datetime import datetime
from threading import Lock


class DatabaseManager:
    """Manages FAISS index and metadata for face embeddings"""
    
    def __init__(self, faiss_index_path, metadata_path, embedding_dim=512):
        """
        Initialize the database manager.
        
        Args:
            faiss_index_path: Path to save/load FAISS index
            metadata_path: Path to save/load metadata JSON
            embedding_dim: Dimension of face embeddings (default 512)
        """
        self.faiss_index_path = faiss_index_path
        self.metadata_path = metadata_path
        self.embedding_dim = embedding_dim
        self.lock = Lock()
        
        # Ensure directories exist
        os.makedirs(os.path.dirname(faiss_index_path) or '.', exist_ok=True)
        os.makedirs(os.path.dirname(metadata_path) or '.', exist_ok=True)
        
        # Load or create index and metadata
        self._load_or_create()
    
    def _load_or_create(self):
        """Load existing index and metadata or create new ones."""
        # Load or create FAISS index
        if os.path.exists(self.faiss_index_path):
            try:
                self.index = faiss.read_index(self.faiss_index_path)
            except Exception as e:
                print(f"Error loading FAISS index: {e}. Creating new index.")
                self.index = faiss.IndexFlatIP(self.embedding_dim)
        else:
            # Use Inner Product for cosine similarity with normalized vectors
            self.index = faiss.IndexFlatIP(self.embedding_dim)
        
        # Load or create metadata
        if os.path.exists(self.metadata_path):
            try:
                with open(self.metadata_path, 'r', encoding='utf-8') as f:
                    self.metadata = json.load(f)
            except Exception as e:
                print(f"Error loading metadata: {e}. Creating new metadata.")
                self.metadata = {'embeddings': [], 'next_id': 0}
        else:
            self.metadata = {'embeddings': [], 'next_id': 0}
        
        # Index rows and metadata entries are matched by position, so they must agree
        if self.index.ntotal != len(self.metadata['embeddings']):
            raise RuntimeError(
                f"Database is inconsistent: FAISS index has {self.index.ntotal} vectors "
                f"but metadata has {len(self.metadata['embeddings'])} entries. "
                f"Delete '{self.faiss_index_path}' and '{self.metadata_path}' to start over."
            )
    
    def add_embeddings(self, embeddings, image_filename, bboxes):
        """
        Add face embeddings to the database.
        
        Args:
            embeddings: List of embedding vectors
            image_filename: Source image filename
            bboxes: List of bounding boxes for each face
            
        Returns:
            List of embedding IDs
        """
        with self.lock:
            ids = []
            timestamp = datetime.now().isoformat()
            
            vectors = np.asarray(embeddings, dtype=np.float32).reshape(-1, self.embedding_dim)
            self.index.add(vectors)
            
            for i, bbox in enumerate(bboxes):
                embedding_id = self.metadata['next_id']
                self.metadata['next_id'] += 1
                
                # Add to metadata
                self.metadata['embeddings'].append({
                    'embedding_id': embedding_id,
                    'image_filename': image_filename,
                    'face_number': i + 1,
                    'bbox': bbox,
                    'upload_timestamp': timestamp
                })
                
                ids.append(embedding_id)
            
            # Save to disk
            self._save()
            
            return ids
    
    def search_similar(self, query_embedding, k=10, threshold=0.5):
        """
        Search for similar faces in the database.
        
        Args:
            query_embedding: Query embedding vector
            k: Maximum number of results
            threshold: Minimum similarity threshold
            
        Returns:
            List of dictionaries with matches:
                - embedding_id
                - image_filename
                - face_number
                - bbox
                - similarity
        """
        with self.lock:
            if self.index.ntotal == 0:
                return []
            
            # Search FAISS index
            query = np.array([query_embedding], dtype=np.float32)
            k = min(k, self.index.ntotal)
            scores, indices = self.index.search(query, k)
            
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(self.metadata['embeddings']):
                    continue
                    
                # Apply threshold filter
                if score < threshold:
                    continue
                
                meta = self.metadata['embeddings'][idx]
                results.append({
                    'embedding_id': meta['embedding_id'],
                    'image_filename': meta['image_filename'],
                    'face_number': meta['face_number'],
                    'bbox': meta['bbox'],
                    'similarity': float(score)
                })
            
            return results
    
    def remove_embeddings(self, image_filename):
        """
        Remove all embeddings for an image.
        
        Note: FAISS IndexFlatIP doesn't support removal, so we rebuild the index.
        
        Args:
            image_filename: Image filename to remove
            
        Returns:
            Number of embeddings removed
        """
        with self.lock:
            # Find indices to remove
            indices_to_remove = set()
            for i, meta in enumerate(self.metadata['embeddings']):
                if meta['image_filename'] == image_filename:
                    indices_to_remove.add(i)
            
            if not indices_to_remove:
                return 0
            
            # Rebuild index without removed entries
            keep = [i for i in range(len(self.metadata['embeddings'])) if i not in indices_to_remove]
            new_index = faiss.IndexFlatIP(self.embedding_dim)
            if keep:
                all_vectors = self.index.reconstruct_n(0, self.index.ntotal)
                new_index.add(np.ascontiguousarray(all_vectors[keep]))
            
            self.metadata = {
                'embeddings': [self.metadata['embeddings'][i] for i in keep],
                'next_id': self.metadata['next_id']
            }
            self.index = new_index
            
            # Save to disk
            self._save()
            
            return len(indices_to_remove)
    
    def get_all_images(self):
        """
        Get a list of all unique images in the database.
        
        Returns:
            List of dictionaries with image info:
                - image_filename
                - face_count
                - upload_timestamp
        """
        with self.lock:
            images = {}
            for meta in self.metadata['embeddings']:
                filename = meta['image_filename']
                if filename not in images:
                    images[filename] = {
                        'image_filename': filename,
                        'face_count': 0,
                        'upload_timestamp': meta['upload_timestamp']
                    }
                images[filename]['face_count'] += 1
            
            return list(images.values())
    
    def get_image_faces(self, image_filename):
        """
        Get all faces for a specific image.
        
        Args:
            image_filename: Image filename
            
        Returns:
            List of face metadata
        """
        with self.lock:
            return [
                meta for meta in self.metadata['embeddings']
                if meta['image_filename'] == image_filename
            ]
    
    def _save(self):
        """
        Save index and metadata to disk.
        
        Each file is written to a temporary file first and then swapped in,
        so a crash during a save cannot leave a half-written file behind.
        """
        index_tmp = self.faiss_index_path + '.tmp'
        metadata_tmp = self.metadata_path + '.tmp'
        
        faiss.write_index(self.index, index_tmp)
        with open(metadata_tmp, 'w', encoding='utf-8') as f:
            json.dump(self.metadata, f, indent=2)
        
        os.replace(index_tmp, self.faiss_index_path)
        os.replace(metadata_tmp, self.metadata_path)
    
    def get_stats(self):
        """
        Get database statistics.
        
        Returns:
            Dictionary with stats
        """
        with self.lock:
            images = set()
            for meta in self.metadata['embeddings']:
                images.add(meta['image_filename'])
            
            return {
                'total_embeddings': self.index.ntotal,
                'total_images': len(images),
                'embedding_dim': self.embedding_dim
            }
    
    def clear(self):
        """Clear all data from the database."""
        with self.lock:
            self.index = faiss.IndexFlatIP(self.embedding_dim)
            self.metadata = {'embeddings': [], 'next_id': 0}
            self._save()
