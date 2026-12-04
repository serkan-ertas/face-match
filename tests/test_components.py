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
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)


def find_model(config_key, pack_file):
    """
    Return a usable model path without downloading anything:
    the file from config.json if present, else the antelopev2 pack file.
    """
    with open(os.path.join(PROJECT_DIR, 'config.json'), encoding='utf-8') as f:
        config = json.load(f)
    local = os.path.join(PROJECT_DIR, config['model_paths'][config_key])
    if os.path.isfile(local):
        return local
    from utils.model_store import find_pack_file
    return find_pack_file(pack_file, download=False)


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
    
    def test_remove_embeddings(self):
        """Test removing embeddings by filename"""
        emb = np.random.randn(512).astype(np.float32)
        emb = emb / np.linalg.norm(emb)
        self.db.add_embeddings([emb], 'to_delete.jpg', [[0, 0, 100, 100]])
        
        initial_count = self.db.index.ntotal
        removed = self.db.remove_embeddings('to_delete.jpg')
        
        self.assertEqual(removed, 1)
        self.assertEqual(self.db.index.ntotal, initial_count - 1)
    
    def test_remove_keeps_other_vectors(self):
        """Remaining vectors must still match their metadata after a removal"""
        vectors = {}
        for name in ['a.jpg', 'b.jpg', 'c.jpg']:
            emb = np.random.randn(512).astype(np.float32)
            emb = emb / np.linalg.norm(emb)
            vectors[name] = emb
            self.db.add_embeddings([emb], name, [[0, 0, 100, 100]])

        self.db.remove_embeddings('b.jpg')

        for name in ['a.jpg', 'c.jpg']:
            results = self.db.search_similar(vectors[name], k=1, threshold=0.0)
            self.assertEqual(results[0]['image_filename'], name)
            self.assertAlmostEqual(results[0]['similarity'], 1.0, places=4)

    def test_persistence(self):
        """Data written to disk is loaded again by a new manager"""
        from utils.database_manager import DatabaseManager

        emb = np.random.randn(512).astype(np.float32)
        emb = emb / np.linalg.norm(emb)
        self.db.add_embeddings([emb], 'saved.jpg', [[0, 0, 100, 100]])

        reloaded = DatabaseManager(self.index_path, self.metadata_path)
        self.assertEqual(reloaded.index.ntotal, 1)
        self.assertEqual(reloaded.get_all_images()[0]['image_filename'], 'saved.jpg')

    def test_get_stats(self):
        """Test getting database stats"""
        stats = self.db.get_stats()
        
        self.assertIn('total_embeddings', stats)
        self.assertIn('total_images', stats)
        self.assertIn('embedding_dim', stats)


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


class TestFaceEmbedder(unittest.TestCase):
    """Tests for FaceEmbedder (requires a downloaded recognition model)"""
    
    @classmethod
    def setUpClass(cls):
        cls.model_path = find_model('embedding_model', 'glintr100.onnx')
        cls.embedder = None
        if cls.model_path:
            from utils.face_embedding import FaceEmbedder
            cls.embedder = FaceEmbedder(cls.model_path, download=False)
    
    def setUp(self):
        if self.embedder is None:
            self.skipTest("Recognition model not found (run the app once to download it)")
    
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
    


class TestSimilarity(unittest.TestCase):
    """Tests for cosine similarity (no model needed)"""
    
    def test_compute_similarity(self):
        """Test similarity computation"""
        from utils.face_embedding import FaceEmbedder
        
        emb1 = np.random.randn(512).astype(np.float32)
        emb1 = emb1 / np.linalg.norm(emb1)
        
        emb2 = emb1.copy()  # Same embedding should have similarity 1
        
        similarity = FaceEmbedder.compute_similarity(emb1, emb2)
        
        self.assertAlmostEqual(similarity, 1.0, places=5)


class TestFaceDetector(unittest.TestCase):
    """Tests for FaceDetector"""
    
    @classmethod
    def setUpClass(cls):
        from utils.face_detection import FaceDetector
        # Without a downloaded model this uses the OpenCV fallback detector,
        # which is not available on OpenCV 5+
        try:
            cls.detector = FaceDetector(
                model_path=find_model('detection_model', 'scrfd_10g_bnkps.onnx'),
                input_size=(640, 640),
                confidence_threshold=0.5,
                download=False
            )
        except RuntimeError:
            cls.detector = None

    def test_detect_no_faces(self):
        """Test detection on blank image (should find no faces)"""
        if self.detector is None:
            self.skipTest("Detection model not found (run the app once to download it)")

        # Create a blank image
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        
        results = self.detector.detect_faces(blank)
        
        self.assertEqual(results, [])
    
    def test_extract_face(self):
        """Test face extraction with expansion"""
        image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        bbox = [100, 100, 200, 200]
        
        from utils.face_detection import FaceDetector
        face = FaceDetector.extract_face(image, bbox, expansion_percentage=0.2)
        
        # 100px box expanded by 20% -> 120px
        self.assertEqual(face.shape[:2], (120, 120))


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
    suite.addTests(loader.loadTestsFromTestCase(TestSimilarity))
    suite.addTests(loader.loadTestsFromTestCase(TestFaceDetector))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    print()
    print("=" * 50)
    if result.wasSuccessful():
        print("All tests passed!")
    else:
        print(f"Tests completed with {len(result.failures)} failure(s) and {len(result.errors)} error(s)")
    print("=" * 50)
    
    return result.wasSuccessful()


if __name__ == '__main__':
    run_tests()
