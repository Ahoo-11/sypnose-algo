"""
Simple Example: Synapse Recommendation Algorithm

This script demonstrates the core recommend() function as specified in the requirements.
Returns top-K recommendations for a given user with configurable relevance/diversity weights.
"""

from synapse_lightweight import LightweightSynapseRecommender

def setup_sample_data():
    """Set up a simple example dataset."""
    
    # Initialize the recommender
    recommender = LightweightSynapseRecommender(embedding_dim=32, walk_length=10, num_walks=3)
    
    # Add user-item interactions (users like items)
    user_interactions = [
        ("user_1", "product_A"), ("user_1", "product_B"), ("user_1", "product_C"),
        ("user_2", "product_B"), ("user_2", "product_D"), ("user_2", "product_E"),
        ("user_3", "product_A"), ("user_3", "product_E"), ("user_3", "product_F"),
        ("user_4", "product_C"), ("user_4", "product_D"), ("user_4", "product_G"),
    ]
    
    # Add item metadata (genres, tags, categories)
    item_metadata = {
        "product_A": ["electronics", "mobile", "premium"],
        "product_B": ["electronics", "computer", "portable"],
        "product_C": ["electronics", "audio", "wireless"],
        "product_D": ["home", "kitchen", "appliance"],
        "product_E": ["books", "fiction", "bestseller"],
        "product_F": ["books", "non_fiction", "educational"],
        "product_G": ["sports", "outdoor", "equipment"],
        "product_H": ["electronics", "gaming", "console"],
        "product_I": ["home", "furniture", "storage"],
        "product_J": ["books", "science", "reference"],
    }
    
    # Load the data
    for user_id, item_id in user_interactions:
        recommender.add_user_item_interaction(user_id, item_id)
    
    for item_id, attributes in item_metadata.items():
        recommender.add_item_attributes(item_id, attributes)
    
    return recommender

def recommend(user_id, K, w1, w2):
    """
    Main recommendation function as specified in requirements.
    
    Args:
        user_id: User identifier
        K: Number of recommendations to return
        w1: Weight for relevance score
        w2: Weight for diversity score
    
    Returns:
        List of tuples (item_id, final_score) sorted by score descending
    """
    
    # Set up the recommender (in practice, this would be pre-trained)
    recommender = setup_sample_data()
    
    # Build graph and generate embeddings
    recommender.build_graph()
    recommender.generate_embeddings()
    
    # Generate recommendations
    recommendations = recommender.recommend(user_id, K, w1, w2)
    
    return recommendations

def main():
    """Demonstrate the recommend() function with different scenarios."""
    
    print("🎯 SYNAPSE RECOMMENDATION ALGORITHM")
    print("📋 Core Function: recommend(user_id, K, w1, w2)")
    print("=" * 50)
    
    # Example 1: Balanced recommendations
    print("\n📊 Example 1: Balanced Recommendations")
    print("-" * 30)
    user_id = "user_1"
    K = 5
    w1, w2 = 0.7, 0.3  # 70% relevance, 30% diversity
    
    recommendations = recommend(user_id, K, w1, w2)
    
    print(f"recommend('{user_id}', {K}, {w1}, {w2})")
    print(f"Returns:")
    for i, (item_id, score) in enumerate(recommendations, 1):
        print(f"  {i}. ('{item_id}', {score:.4f})")
    
    # Example 2: Relevance-focused
    print("\n🎯 Example 2: Relevance-Focused")
    print("-" * 30)
    w1, w2 = 0.9, 0.1  # 90% relevance, 10% diversity
    
    recommendations = recommend(user_id, K, w1, w2)
    
    print(f"recommend('{user_id}', {K}, {w1}, {w2})")
    print(f"Returns:")
    for i, (item_id, score) in enumerate(recommendations, 1):
        print(f"  {i}. ('{item_id}', {score:.4f})")
    
    # Example 3: Diversity-focused
    print("\n🌟 Example 3: Diversity-Focused")
    print("-" * 30)
    w1, w2 = 0.3, 0.7  # 30% relevance, 70% diversity
    
    recommendations = recommend(user_id, K, w1, w2)
    
    print(f"recommend('{user_id}', {K}, {w1}, {w2})")
    print(f"Returns:")
    for i, (item_id, score) in enumerate(recommendations, 1):
        print(f"  {i}. ('{item_id}', {score:.4f})")
    
    # Example 4: Different user
    print("\n👤 Example 4: Different User")
    print("-" * 30)
    user_id = "user_2"
    K = 3
    w1, w2 = 0.6, 0.4
    
    recommendations = recommend(user_id, K, w1, w2)
    
    print(f"recommend('{user_id}', {K}, {w1}, {w2})")
    print(f"Returns:")
    for i, (item_id, score) in enumerate(recommendations, 1):
        print(f"  {i}. ('{item_id}', {score:.4f})")
    
    print("\n" + "=" * 50)
    print("✅ Function successfully returns ranked item IDs with scores!")
    print("🔧 Algorithm balances relevance and serendipity as specified")

if __name__ == "__main__":
    main()