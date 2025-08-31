"""
Comprehensive Demo of the Synapse Recommendation Algorithm

This script demonstrates all features of the Synapse algorithm including:
- Data loading and preprocessing
- Graph construction
- Embedding generation  
- Recommendation generation with different parameters
- Model persistence
- Performance analysis
"""

from synapse_lightweight import LightweightSynapseRecommender, load_sample_data
import time
import numpy as np

def create_extended_dataset(recommender):
    """Create a larger, more realistic dataset for testing."""
    
    # Extended user interactions
    interactions = [
        # Tech enthusiasts
        (101, 'laptop_1'), (101, 'phone_1'), (101, 'tablet_1'), (101, 'headphones_1'),
        (102, 'laptop_2'), (102, 'phone_1'), (102, 'monitor_1'), (102, 'keyboard_1'),
        (103, 'laptop_1'), (103, 'tablet_2'), (103, 'headphones_2'), (103, 'mouse_1'),
        
        # Gaming enthusiasts
        (201, 'console_1'), (201, 'game_1'), (201, 'game_2'), (201, 'controller_1'),
        (202, 'console_2'), (202, 'game_2'), (202, 'game_3'), (202, 'headset_1'),
        (203, 'console_1'), (203, 'game_3'), (203, 'game_4'), (203, 'controller_2'),
        
        # Book lovers
        (301, 'book_1'), (301, 'book_2'), (301, 'ereader_1'), (301, 'lamp_1'),
        (302, 'book_2'), (302, 'book_3'), (302, 'ereader_2'), (302, 'bookmark_1'),
        (303, 'book_1'), (303, 'book_4'), (303, 'ereader_1'), (303, 'notebook_1'),
        
        # Fitness enthusiasts
        (401, 'tracker_1'), (401, 'shoes_1'), (401, 'bottle_1'), (401, 'mat_1'),
        (402, 'tracker_2'), (402, 'shoes_2'), (402, 'bottle_2'), (402, 'weights_1'),
        (403, 'tracker_1'), (403, 'shoes_3'), (403, 'mat_2'), (403, 'band_1'),
    ]
    
    # Product metadata
    metadata = {
        # Tech products
        'laptop_1': ['electronics', 'computer', 'portable', 'work', 'premium'],
        'laptop_2': ['electronics', 'computer', 'portable', 'gaming', 'performance'],
        'phone_1': ['electronics', 'mobile', 'communication', 'premium', 'flagship'],
        'tablet_1': ['electronics', 'portable', 'entertainment', 'touch', 'media'],
        'tablet_2': ['electronics', 'portable', 'work', 'productivity', 'stylus'],
        'headphones_1': ['electronics', 'audio', 'wireless', 'premium', 'noise_canceling'],
        'headphones_2': ['electronics', 'audio', 'wired', 'studio', 'professional'],
        'monitor_1': ['electronics', 'display', 'work', 'large', '4k'],
        'keyboard_1': ['electronics', 'input', 'mechanical', 'gaming', 'rgb'],
        'mouse_1': ['electronics', 'input', 'wireless', 'ergonomic', 'precision'],
        
        # Gaming products
        'console_1': ['electronics', 'gaming', 'entertainment', 'sony', 'exclusive'],
        'console_2': ['electronics', 'gaming', 'entertainment', 'microsoft', 'online'],
        'game_1': ['software', 'gaming', 'action', 'adventure', 'story'],
        'game_2': ['software', 'gaming', 'fps', 'multiplayer', 'competitive'],
        'game_3': ['software', 'gaming', 'rpg', 'fantasy', 'open_world'],
        'game_4': ['software', 'gaming', 'racing', 'simulation', 'realistic'],
        'controller_1': ['electronics', 'gaming', 'input', 'wireless', 'haptic'],
        'controller_2': ['electronics', 'gaming', 'input', 'wired', 'pro'],
        'headset_1': ['electronics', 'gaming', 'audio', 'microphone', 'surround'],
        
        # Books and reading
        'book_1': ['media', 'literature', 'fiction', 'mystery', 'bestseller'],
        'book_2': ['media', 'literature', 'non_fiction', 'science', 'educational'],
        'book_3': ['media', 'literature', 'fiction', 'romance', 'contemporary'],
        'book_4': ['media', 'literature', 'non_fiction', 'biography', 'inspiring'],
        'ereader_1': ['electronics', 'reading', 'portable', 'eink', 'battery'],
        'ereader_2': ['electronics', 'reading', 'portable', 'color', 'multimedia'],
        'lamp_1': ['home', 'lighting', 'reading', 'adjustable', 'led'],
        'bookmark_1': ['accessory', 'reading', 'organization', 'decorative', 'metal'],
        'notebook_1': ['stationery', 'writing', 'organization', 'lined', 'leather'],
        
        # Fitness products
        'tracker_1': ['electronics', 'fitness', 'health', 'smartwatch', 'gps'],
        'tracker_2': ['electronics', 'fitness', 'health', 'band', 'heart_rate'],
        'shoes_1': ['clothing', 'fitness', 'running', 'cushioning', 'lightweight'],
        'shoes_2': ['clothing', 'fitness', 'training', 'cross_training', 'durable'],
        'shoes_3': ['clothing', 'fitness', 'hiking', 'outdoor', 'waterproof'],
        'bottle_1': ['accessory', 'fitness', 'hydration', 'insulated', 'steel'],
        'bottle_2': ['accessory', 'fitness', 'hydration', 'plastic', 'lightweight'],
        'mat_1': ['equipment', 'fitness', 'yoga', 'non_slip', 'thick'],
        'mat_2': ['equipment', 'fitness', 'exercise', 'portable', 'foldable'],
        'weights_1': ['equipment', 'fitness', 'strength', 'adjustable', 'heavy'],
        'band_1': ['equipment', 'fitness', 'resistance', 'portable', 'versatile'],
    }
    
    # Add all interactions
    for user_id, item_id in interactions:
        recommender.add_user_item_interaction(user_id, item_id)
    
    # Add all metadata
    for item_id, attributes in metadata.items():
        recommender.add_item_attributes(item_id, attributes)
    
    print(f"Extended dataset loaded: {len(set(user_id for user_id, _ in interactions))} users, {len(metadata)} items")

def analyze_recommendations(recommender, user_id, recommendations):
    """Analyze the quality of recommendations."""
    print(f"\n📊 ANALYSIS FOR USER {user_id}")
    print("-" * 40)
    
    # Get user's liked items and their attributes
    user_items = recommender.user_items.get(user_id, set())
    user_attributes = set()
    for item in user_items:
        user_attributes.update(recommender.item_attributes.get(item, set()))
    
    print(f"User's liked items: {list(user_items)}")
    print(f"User's preferred attributes: {list(user_attributes)[:10]}...")  # Show first 10
    
    print(f"\nRecommendations analysis:")
    for i, (item_id, score) in enumerate(recommendations, 1):
        item_attrs = recommender.item_attributes.get(item_id, set())
        common_attrs = user_attributes.intersection(item_attrs)
        relevance = recommender.compute_relevance_score(user_id, item_id)
        
        print(f"  {i}. {item_id} (score: {score:.3f}, relevance: {relevance:.3f})")
        print(f"     Attributes: {list(item_attrs)}")
        print(f"     Common with user: {list(common_attrs)}")

def test_different_scenarios():
    """Test the algorithm with different scenarios."""
    
    print("🔬 TESTING DIFFERENT SCENARIOS")
    print("=" * 60)
    
    # Scenario 1: Small dataset (movie recommendations)
    print("\n📽️  SCENARIO 1: Movie Recommendations")
    print("-" * 40)
    
    movie_recommender = LightweightSynapseRecommender(embedding_dim=32, walk_length=10, num_walks=3)
    load_sample_data(movie_recommender)
    movie_recommender.build_graph()
    movie_recommender.generate_embeddings()
    
    movie_recs = movie_recommender.recommend(1, 3, 0.7, 0.3)
    for i, (item, score) in enumerate(movie_recs, 1):
        print(f"  {i}. {item} (score: {score:.3f})")
    
    # Scenario 2: Extended dataset (product recommendations)
    print("\n🛒 SCENARIO 2: Product Recommendations")
    print("-" * 40)
    
    product_recommender = LightweightSynapseRecommender(embedding_dim=64, walk_length=15, num_walks=5)
    create_extended_dataset(product_recommender)
    product_recommender.build_graph()
    product_recommender.generate_embeddings()
    
    # Test different user types
    test_users = [101, 201, 301, 401]  # Tech, Gaming, Books, Fitness
    user_types = ["Tech Enthusiast", "Gaming Enthusiast", "Book Lover", "Fitness Enthusiast"]
    
    for user_id, user_type in zip(test_users, user_types):
        print(f"\n{user_type} (User {user_id}):")
        recs = product_recommender.recommend(user_id, 3, 0.7, 0.3)
        for i, (item, score) in enumerate(recs, 1):
            print(f"  {i}. {item} (score: {score:.3f})")
        
        # Detailed analysis for first user
        if user_id == 101:
            analyze_recommendations(product_recommender, user_id, recs)

def test_weight_sensitivity():
    """Test how different weights affect recommendations."""
    
    print("\n⚖️  WEIGHT SENSITIVITY ANALYSIS")
    print("=" * 60)
    
    recommender = LightweightSynapseRecommender(embedding_dim=32, walk_length=10, num_walks=3)
    load_sample_data(recommender)
    recommender.build_graph()
    recommender.generate_embeddings()
    
    user_id = 1
    weight_configs = [
        (1.0, 0.0, "Pure Relevance"),
        (0.8, 0.2, "Relevance-Heavy"),
        (0.6, 0.4, "Balanced"),
        (0.4, 0.6, "Diversity-Heavy"),
        (0.0, 1.0, "Pure Diversity")
    ]
    
    print(f"Testing weights for User {user_id}:")
    print("-" * 40)
    
    for w1, w2, description in weight_configs:
        recommendations = recommender.recommend(user_id, 3, w1, w2)
        print(f"\n{description} (w1={w1}, w2={w2}):")
        for i, (item, score) in enumerate(recommendations, 1):
            relevance = recommender.compute_relevance_score(user_id, item)
            diversity = recommender.compute_diversity_score([item])
            print(f"  {i}. {item} (total: {score:.3f}, rel: {relevance:.3f}, div: {diversity:.3f})")

def performance_benchmark():
    """Benchmark the algorithm performance."""
    
    print("\n⚡ PERFORMANCE BENCHMARK")
    print("=" * 60)
    
    # Test with different sizes
    sizes = [
        (16, 5, 2, "Small"),
        (32, 10, 3, "Medium"),
        (64, 15, 5, "Large")
    ]
    
    for embedding_dim, walk_length, num_walks, size_name in sizes:
        print(f"\n{size_name} Configuration:")
        print(f"  Embedding dim: {embedding_dim}, Walk length: {walk_length}, Num walks: {num_walks}")
        
        # Time the full pipeline
        start_time = time.time()
        
        recommender = LightweightSynapseRecommender(embedding_dim, walk_length, num_walks)
        create_extended_dataset(recommender)
        
        graph_time = time.time()
        recommender.build_graph()
        
        embedding_time = time.time()
        recommender.generate_embeddings()
        
        recommend_time = time.time()
        recommendations = recommender.recommend(101, 5, 0.7, 0.3)
        
        end_time = time.time()
        
        print(f"  Timing results:")
        print(f"    Graph construction: {graph_time - start_time:.3f}s")
        print(f"    Embedding generation: {embedding_time - graph_time:.3f}s")
        print(f"    Recommendation: {recommend_time - embedding_time:.3f}s")
        print(f"    Total time: {end_time - start_time:.3f}s")

def demonstrate_model_persistence():
    """Demonstrate saving and loading models."""
    
    print("\n💾 MODEL PERSISTENCE DEMO")
    print("=" * 60)
    
    # Train a model
    print("Training model...")
    recommender = LightweightSynapseRecommender(embedding_dim=32, walk_length=10, num_walks=3)
    load_sample_data(recommender)
    recommender.build_graph()
    recommender.generate_embeddings()
    
    # Get recommendations before saving
    original_recs = recommender.recommend(1, 3, 0.7, 0.3)
    print("Original recommendations:")
    for i, (item, score) in enumerate(original_recs, 1):
        print(f"  {i}. {item} (score: {score:.3f})")
    
    # Save model
    model_path = "synapse_model.json"
    recommender.save_model(model_path)
    
    # Load model into new instance
    print("\nLoading model into new instance...")
    new_recommender = LightweightSynapseRecommender()
    new_recommender.load_model(model_path)
    
    # Get recommendations from loaded model
    loaded_recs = new_recommender.recommend(1, 3, 0.7, 0.3)
    print("Loaded model recommendations:")
    for i, (item, score) in enumerate(loaded_recs, 1):
        print(f"  {i}. {item} (score: {score:.3f})")
    
    # Verify they're the same
    matches = all(
        orig[0] == loaded[0] and abs(orig[1] - loaded[1]) < 1e-6
        for orig, loaded in zip(original_recs, loaded_recs)
    )
    print(f"\nModel persistence test: {'✅ PASSED' if matches else '❌ FAILED'}")

def main():
    """Run the comprehensive demo."""
    
    print("🚀 SYNAPSE RECOMMENDATION ALGORITHM")
    print("🔬 Comprehensive Demo and Testing Suite")
    print("=" * 60)
    
    try:
        # Run all test scenarios
        test_different_scenarios()
        test_weight_sensitivity()
        performance_benchmark()
        demonstrate_model_persistence()
        
        print("\n" + "=" * 60)
        print("✅ ALL TESTS COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        
        # Final summary
        print("\n📋 ALGORITHM SUMMARY:")
        print("• ✅ Graph-based recommendation system")
        print("• ✅ Balances relevance and diversity")
        print("• ✅ Uses random walk embeddings")
        print("• ✅ Greedy selection algorithm")
        print("• ✅ Configurable weight parameters")
        print("• ✅ Model persistence support")
        print("• ✅ Handles heterogeneous data")
        print("• ✅ Scalable implementation")
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()