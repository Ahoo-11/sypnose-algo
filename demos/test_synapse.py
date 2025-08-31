"""
Test file for the Synapse Recommendation Algorithm.

This file contains unit tests and integration tests to validate the correctness
of the recommendation algorithm implementation.
"""

import unittest
import numpy as np
from synapse_recommender import SynapseRecommender, load_sample_data

class TestSynapseRecommender(unittest.TestCase):
    """Test cases for the Synapse recommendation algorithm."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        self.recommender = SynapseRecommender(embedding_dim=32, walk_length=10, num_walks=3)
        
        # Add some test data
        self.recommender.add_user_item_interaction(1, 'item_1')
        self.recommender.add_user_item_interaction(1, 'item_2')
        self.recommender.add_user_item_interaction(2, 'item_2')
        self.recommender.add_user_item_interaction(2, 'item_3')
        
        self.recommender.add_item_attributes('item_1', ['genre_a', 'tag_x'])
        self.recommender.add_item_attributes('item_2', ['genre_b', 'tag_y'])
        self.recommender.add_item_attributes('item_3', ['genre_a', 'tag_z'])
        self.recommender.add_item_attributes('item_4', ['genre_c', 'tag_x'])
    
    def test_data_structures(self):
        """Test that data is properly stored in internal structures."""
        self.assertIn(1, self.recommender.users)
        self.assertIn(2, self.recommender.users)
        self.assertIn('item_1', self.recommender.items)
        self.assertIn('genre_a', self.recommender.attributes)
        
        self.assertEqual(self.recommender.user_items[1], {'item_1', 'item_2'})
        self.assertEqual(self.recommender.user_items[2], {'item_2', 'item_3'})
        
        self.assertEqual(self.recommender.item_attributes['item_1'], {'genre_a', 'tag_x'})
    
    def test_graph_construction(self):
        """Test that the graph is constructed correctly."""
        self.recommender.build_graph()
        
        # Check that all nodes are present
        self.assertIn('user_1', self.recommender.graph.nodes())
        self.assertIn('item_1', self.recommender.graph.nodes())
        self.assertIn('attr_genre_a', self.recommender.graph.nodes())
        
        # Check that edges exist
        self.assertTrue(self.recommender.graph.has_edge('user_1', 'item_1'))
        self.assertTrue(self.recommender.graph.has_edge('item_1', 'attr_genre_a'))
    
    def test_embedding_generation(self):
        """Test that embeddings are generated correctly."""
        self.recommender.build_graph()
        self.recommender.generate_embeddings()
        
        # Check that embeddings exist for nodes
        self.assertIn('user_1', self.recommender.embeddings)
        self.assertIn('item_1', self.recommender.embeddings)
        
        # Check that user vectors are computed
        self.assertIn(1, self.recommender.user_vectors)
        self.assertEqual(len(self.recommender.user_vectors[1]), self.recommender.embedding_dim)
    
    def test_relevance_score(self):
        """Test relevance score computation."""
        self.recommender.build_graph()
        self.recommender.generate_embeddings()
        
        score = self.recommender.compute_relevance_score(1, 'item_1')
        self.assertIsInstance(score, float)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)
    
    def test_diversity_score(self):
        """Test diversity score computation."""
        self.recommender.build_graph()
        self.recommender.generate_embeddings()
        
        # Single item should have 0 diversity
        diversity_single = self.recommender.compute_diversity_score(['item_1'])
        self.assertEqual(diversity_single, 0.0)
        
        # Multiple items should have positive diversity
        diversity_multiple = self.recommender.compute_diversity_score(['item_1', 'item_2'])
        self.assertGreaterEqual(diversity_multiple, 0.0)
    
    def test_recommend_function(self):
        """Test the main recommend function."""
        self.recommender.build_graph()
        self.recommender.generate_embeddings()
        
        recommendations = self.recommender.recommend(user_id=1, K=2, w1=0.7, w2=0.3)
        
        # Should return recommendations
        self.assertIsInstance(recommendations, list)
        self.assertLessEqual(len(recommendations), 2)
        
        # Each recommendation should be a tuple (item_id, score)
        for item_id, score in recommendations:
            self.assertIsInstance(item_id, str)
            self.assertIsInstance(score, float)
            
        # Recommended items should not be in user's liked items
        user_liked = self.recommender.user_items.get(1, set())
        for item_id, _ in recommendations:
            self.assertNotIn(item_id, user_liked)
    
    def test_unknown_user(self):
        """Test behavior with unknown user."""
        self.recommender.build_graph()
        self.recommender.generate_embeddings()
        
        recommendations = self.recommender.recommend(user_id=999, K=5)
        self.assertIsInstance(recommendations, list)

class TestSampleData(unittest.TestCase):
    """Test the sample data loading and full algorithm execution."""
    
    def test_full_algorithm_with_sample_data(self):
        """Test the complete algorithm pipeline with sample data."""
        recommender = SynapseRecommender(embedding_dim=32, walk_length=10, num_walks=3)
        
        # Load sample data
        load_sample_data(recommender)
        
        # Build graph and generate embeddings
        recommender.build_graph()
        recommender.generate_embeddings()
        
        # Test recommendations for different users
        for user_id in [1, 2, 3]:
            recommendations = recommender.recommend(user_id, K=3, w1=0.7, w2=0.3)
            
            self.assertIsInstance(recommendations, list)
            self.assertGreaterEqual(len(recommendations), 0)
            
            # Check that scores are valid
            for item_id, score in recommendations:
                self.assertIsInstance(score, float)
                self.assertFalse(np.isnan(score))

def run_algorithm_demo():
    """Demonstrate the algorithm with detailed output."""
    print("=" * 60)
    print("SYNAPSE RECOMMENDATION ALGORITHM DEMO")
    print("=" * 60)
    
    # Initialize recommender
    recommender = SynapseRecommender(embedding_dim=64, walk_length=30, num_walks=5)
    
    # Load sample data
    print("\n1. Loading sample data...")
    load_sample_data(recommender)
    print(f"   - Users: {len(recommender.users)}")
    print(f"   - Items: {len(recommender.items)}")
    print(f"   - Attributes: {len(recommender.attributes)}")
    
    # Build graph
    print("\n2. Building heterogeneous graph...")
    recommender.build_graph()
    print(f"   - Nodes: {recommender.graph.number_of_nodes()}")
    print(f"   - Edges: {recommender.graph.number_of_edges()}")
    
    # Generate embeddings
    print("\n3. Generating Node2Vec embeddings...")
    recommender.generate_embeddings()
    print(f"   - Embedding dimension: {recommender.embedding_dim}")
    print(f"   - Generated embeddings for {len(recommender.embeddings)} nodes")
    
    # Test different weight combinations
    print("\n4. Testing different relevance/diversity weight combinations...")
    print("-" * 60)
    
    user_id = 1
    K = 5
    
    weight_combinations = [
        (1.0, 0.0),  # Pure relevance
        (0.7, 0.3),  # Balanced (default)
        (0.5, 0.5),  # Equal weights
        (0.3, 0.7),  # Diversity-focused
        (0.0, 1.0),  # Pure diversity
    ]
    
    for w1, w2 in weight_combinations:
        print(f"\nWeights: Relevance={w1}, Diversity={w2}")
        recommendations = recommender.recommend(user_id, K, w1, w2)
        
        print(f"Top-{K} recommendations for user {user_id}:")
        for i, (item_id, score) in enumerate(recommendations, 1):
            relevance = recommender.compute_relevance_score(user_id, item_id)
            diversity = recommender.compute_diversity_score([item_id])
            print(f"  {i}. {item_id} (Final: {score:.4f}, Rel: {relevance:.4f}, Div: {diversity:.4f})")
    
    print("\n" + "=" * 60)
    print("DEMO COMPLETED SUCCESSFULLY")
    print("=" * 60)

if __name__ == "__main__":
    # Run unit tests
    print("Running unit tests...")
    unittest.main(argv=[''], exit=False, verbosity=2)
    
    # Run demo
    print("\n" * 2)
    run_algorithm_demo()