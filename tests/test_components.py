"""
Unit Tests for Face Recognition Service Components
"""
import os
import sys
import unittest
import numpy as np
import cv2
import tempfile
import json

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestDatabaseManager(unittest.TestCase):
    """Tests for DatabaseManager"""
    
    def setUp(self):
        """Set up test database"""
        self.temp_dir = tempfile.mkdtemp()
        self.index_path = os.path.join(self.temp_dir, 'test.index')
        self.metadata_path = os.path.join(self.temp_dir, 'test.json')
        
        from utils.database_manager import DatabaseManager
        self.db = DatabaseManager(self.index_path, self.metadata_path)
    
    def tearDown(self):
        """Clean up test files"""
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_add_embeddings(self):
        """Test adding embeddings to database"""
        # Create fake embeddings (512D, normalized)
        embedding = np.random.randn(512).astype(np.float32)
        embedding = embedding / np.linalg.norm(embedding)
        
        ids = self.db.add_embeddings([embedding], 'test_image.jpg', [[0, 0, 100, 100]])
        
        self.assertEqual(len(ids), 1)
        self.assertEqual(self.db.index.ntotal, 1)
        print("✓ test_add_embeddings passed")
    
    def test_search_similar(self):
        """Test searching for similar embeddings"""
        # Add some embeddings
        for i in range(5):
            emb = np.random.randn(512).astype(np.float32)
            emb = emb / np.linalg.norm(emb)
            self.db.add_embeddings([emb], f'image_{i}.jpg', [[0, 0, 100, 100]])
        
        # Search with a random query
        query = np.random.randn(512).astype(np.float32)
        query = query / np.linalg.norm(query)
        
        results = self.db.search_similar(query, k=3, threshold=0.0)
        
        self.assertLessEqual(len(results), 3)
        print("✓ test_search_similar passed")
    
    def test_remove_embeddings(self):
        """Test removing embeddings by filename"""
        emb = np.random.randn(512).astype(np.float32)
        emb = emb / np.linalg.norm(emb)
        self.db.add_embeddings([emb], 'to_delete.jpg', [[0, 0, 100, 100]])
        
        initial_count = self.db.index.ntotal
        removed = self.db.remove_embeddings('to_delete.jpg')
        
        self.assertEqual(removed, 1)
        self.assertEqual(self.db.index.ntotal, initial_count - 1)
        print("✓ test_remove_embeddings passed")
    
    def test_get_stats(self):
        """Test getting database stats"""
        stats = self.db.get_stats()
        
        self.assertIn('total_embeddings', stats)
        self.assertIn('total_images', stats)
        self.assertIn('embedding_dim', stats)
        print("✓ test_get_stats passed")


class TestFaceAlignment(unittest.TestCase):
    """Tests for FaceAligner"""
    
    def setUp(self):
        """Set up aligner"""
        from utils.face_alignment import FaceAligner
        self.aligner = FaceAligner(output_size=(112, 112))
    
    def test_simple_align(self):
        """Test simple alignment (resize) without landmarks"""
        # Create a dummy face image
        face = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
        
        aligned = self.aligner.align_face(face, bbox=[0, 0, 200, 200])
        
        self.assertIsNotNone(aligned)
        self.assertEqual(aligned.shape[:2], (112, 112))
        print("✓ test_simple_align passed")
    
    def test_align_with_landmarks(self):
        """Test alignment with 5-point landmarks"""
        face = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
        
        # Standard 5-point landmarks (eyes, nose, mouth corners)
        landmarks = [
            [70, 70],   # left eye
            [130, 70],  # right eye
            [100, 110], # nose
            [75, 150],  # left mouth
            [125, 150]  # right mouth
        ]
        
        aligned = self.aligner.align_face(face, landmarks=landmarks)
        
        self.assertIsNotNone(aligned)
        self.assertEqual(aligned.shape[:2], (112, 112))
        print("✓ test_align_with_landmarks passed")


class TestFaceEmbedder(unittest.TestCase):
    """Tests for FaceEmbedder (requires model file)"""
    
    @classmethod
    def setUpClass(cls):
        """Check if model exists"""
        cls.model_path = 'models/model.onnx'
        cls.model_exists = os.path.exists(cls.model_path)
        if not cls.model_exists:
            print(f"⚠ Skipping FaceEmbedder tests - model not found at {cls.model_path}")
    
    def setUp(self):
        if not self.model_exists:
            self.skipTest("Model file not found")
        
        from utils.face_embedding import FaceEmbedder
        self.embedder = FaceEmbedder(self.model_path)
    
    def test_get_embedding(self):
        """Test generating an embedding"""
        # Create a dummy aligned face (112x112)
        face = np.random.randint(0, 255, (112, 112, 3), dtype=np.uint8)
        
        embedding = self.embedder.get_embedding(face)
        
        self.assertIsNotNone(embedding)
        self.assertEqual(embedding.shape, (512,))
        # Check normalization
        norm = np.linalg.norm(embedding)
        self.assertAlmostEqual(norm, 1.0, places=5)
        print("✓ test_get_embedding passed")
    
    def test_compute_similarity(self):
        """Test similarity computation"""
        emb1 = np.random.randn(512).astype(np.float32)
        emb1 = emb1 / np.linalg.norm(emb1)
        
        emb2 = emb1.copy()  # Same embedding should have similarity 1
        
        similarity = self.embedder.compute_similarity(emb1, emb2)
        
        self.assertAlmostEqual(similarity, 1.0, places=5)
        print("✓ test_compute_similarity passed")


class TestFaceDetector(unittest.TestCase):
    """Tests for FaceDetector"""
    
    def setUp(self):
        from utils.face_detection import FaceDetector
        self.detector = FaceDetector(
            input_size=(640, 640),
            confidence_threshold=0.5
        )
    
    def test_detect_no_faces(self):
        """Test detection on blank image (should find no faces)"""
        # Create a blank image
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        
        results = self.detector.detect_faces(blank)
        
        self.assertIsInstance(results, list)
        print("✓ test_detect_no_faces passed")
    
    def test_extract_face(self):
        """Test face extraction with expansion"""
        image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        bbox = [100, 100, 200, 200]
        
        face = self.detector.extract_face(image, bbox, expansion_percentage=0.2)
        
        self.assertIsNotNone(face)
        self.assertGreater(face.size, 0)
        print("✓ test_extract_face passed")


def run_tests():
    """Run all tests and print results"""
    print("=" * 50)
    print("Running Face Recognition Service Unit Tests")
    print("=" * 50)
    print()
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add test classes
    suite.addTests(loader.loadTestsFromTestCase(TestDatabaseManager))
    suite.addTests(loader.loadTestsFromTestCase(TestFaceAlignment))
    suite.addTests(loader.loadTestsFromTestCase(TestFaceEmbedder))
    suite.addTests(loader.loadTestsFromTestCase(TestFaceDetector))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    print()
    print("=" * 50)
    if result.wasSuccessful():
        print("All tests passed! ✓")
    else:
        print(f"Tests completed with {len(result.failures)} failure(s) and {len(result.errors)} error(s)")
    print("=" * 50)
    
    return result.wasSuccessful()


if __name__ == '__main__':
    run_tests()
