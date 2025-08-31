"""
Enhanced Synapse Algorithm Demo

Demonstrates the advanced diversity metrics including:
- Category coverage diversity
- Novelty scoring based on item popularity  
- Intra-list diversity
- Multi-component scoring

This shows how the algorithm achieves better serendipity while maintaining relevance.
"""

from synapse_lightweight import LightweightSynapseRecommender, load_sample_data

def create_rich_dataset():
    """Create a dataset with clear category patterns for demonstration."""
    
    recommender = LightweightSynapseRecommender(embedding_dim=32, walk_length=10, num_walks=3)
    
    # Users with distinct preferences
    interactions = [
        # Tech enthusiast - likes electronics
        ("tech_user", "laptop"), ("tech_user", "smartphone"), ("tech_user", "tablet"),
        ("tech_user", "headphones"), ("tech_user", "smartwatch"),
        
        # Book lover - likes reading materials
        ("book_user", "fiction_novel"), ("book_user", "biography"), ("book_user", "ebook_reader"),
        ("book_user", "reading_lamp"), ("book_user", "bookmark"),
        
        # Fitness enthusiast - likes sports/health items
        ("fitness_user", "running_shoes"), ("fitness_user", "fitness_tracker"), 
        ("fitness_user", "yoga_mat"), ("fitness_user", "protein_powder"),
        
        # Diverse user - likes various categories
        ("diverse_user", "laptop"), ("diverse_user", "fiction_novel"), 
        ("diverse_user", "running_shoes"), ("diverse_user", "cooking_pan"),
    ]
    
    # Rich item metadata with clear categories
    metadata = {
        # Electronics (popular category)
        "laptop": ["electronics", "computer", "work", "portable"],
        "smartphone": ["electronics", "mobile", "communication", "essential"],
        "tablet": ["electronics", "entertainment", "portable", "touch"],
        "headphones": ["electronics", "audio", "music", "personal"],
        "smartwatch": ["electronics", "wearable", "fitness", "smart"],
        "gaming_console": ["electronics", "gaming", "entertainment", "social"],
        "camera": ["electronics", "photography", "creative", "professional"],
        
        # Books & Reading (medium popularity)
        "fiction_novel": ["books", "literature", "entertainment", "story"],
        "biography": ["books", "non_fiction", "educational", "inspiring"],
        "cookbook": ["books", "practical", "food", "skills"],
        "ebook_reader": ["electronics", "books", "portable", "convenient"],
        "reading_lamp": ["home", "lighting", "books", "functional"],
        "bookmark": ["accessories", "books", "organization", "decorative"],
        
        # Fitness & Sports (medium popularity)  
        "running_shoes": ["sports", "fitness", "footwear", "health"],
        "fitness_tracker": ["electronics", "fitness", "health", "monitoring"],
        "yoga_mat": ["sports", "fitness", "equipment", "wellness"],
        "protein_powder": ["health", "nutrition", "fitness", "supplement"],
        "dumbbells": ["sports", "fitness", "strength", "equipment"],
        
        # Home & Kitchen (less popular)
        "cooking_pan": ["home", "kitchen", "cooking", "essential"],
        "coffee_maker": ["home", "kitchen", "appliance", "convenience"],
        "decorative_plant": ["home", "decoration", "nature", "aesthetic"],
        
        # Niche categories (rare/novel)
        "vintage_record": ["music", "vintage", "collectible", "rare"],
        "artisan_soap": ["personal_care", "handmade", "luxury", "unique"],
        "telescope": ["science", "astronomy", "educational", "specialized"],
        "calligraphy_set": ["art", "creative", "traditional", "skill_building"],
    }
    
    # Load data
    for user_id, item_id in interactions:
        recommender.add_user_item_interaction(user_id, item_id)
    
    for item_id, attributes in metadata.items():
        recommender.add_item_attributes(item_id, attributes)
    
    return recommender

def analyze_recommendations_detailed(recommender, user_id, recommendations):
    """Provide detailed analysis of recommendation quality."""
    
    print(f"\n📊 DETAILED ANALYSIS for {user_id}")
    print("=" * 50)
    
    # User's profile
    user_items = recommender.user_items.get(user_id, set())
    user_categories = set()
    for item in user_items:
        user_categories.update(recommender.item_attributes.get(item, set()))
    
    print(f"👤 User Profile:")
    print(f"   Liked items: {list(user_items)}")
    print(f"   Preferred categories: {list(user_categories)}")
    
    print(f"\n🎯 Recommendations Analysis:")
    
    for i, (item_id, score, breakdown) in enumerate(recommendations, 1):
        item_attrs = recommender.item_attributes.get(item_id, set())
        common_attrs = user_categories.intersection(item_attrs)
        popularity = recommender.item_popularity.get(item_id, 0)
        
        print(f"\n  {i}. {item_id} (Total Score: {score:.3f})")
        print(f"     📋 Attributes: {list(item_attrs)}")
        print(f"     🔗 Common with user: {list(common_attrs) if common_attrs else 'None (Discovery!)'}")
        print(f"     📈 Popularity: {popularity:.3f} ({'Popular' if popularity > 0.1 else 'Novel'})")
        print(f"     📊 Score Breakdown:")
        print(f"        • Relevance: {breakdown['relevance']:.3f}")
        print(f"        • Category Diversity: {breakdown['category_diversity']:.3f}")
        print(f"        • Intra-list Diversity: {breakdown['intra_diversity']:.3f}")
        print(f"        • Novelty: {breakdown['novelty']:.3f}")

def compare_algorithms():
    """Compare original vs enhanced algorithm."""
    
    print("🔬 ALGORITHM COMPARISON")
    print("=" * 60)
    
    recommender = create_rich_dataset()
    recommender.build_graph()
    recommender.generate_embeddings()
    
    user_id = "tech_user"
    K = 4
    
    # Original algorithm
    print(f"\n📊 ORIGINAL ALGORITHM (Simple Diversity)")
    print("-" * 40)
    original_recs = recommender.recommend(user_id, K, w1=0.6, w2=0.4)
    
    for i, (item_id, score) in enumerate(original_recs, 1):
        relevance = recommender.compute_relevance_score(user_id, item_id)
        diversity = recommender.compute_diversity_score([item_id])
        print(f"  {i}. {item_id} (Score: {score:.3f}, Rel: {relevance:.3f}, Div: {diversity:.3f})")
    
    # Enhanced algorithm  
    print(f"\n🚀 ENHANCED ALGORITHM (Advanced Diversity)")
    print("-" * 40)
    enhanced_recs = recommender.recommend_enhanced(
        user_id, K, w_relevance=0.4, w_diversity=0.4, w_novelty=0.2
    )
    
    for i, (item_id, score, breakdown) in enumerate(enhanced_recs, 1):
        print(f"  {i}. {item_id} (Score: {score:.3f})")
        print(f"      Rel: {breakdown['relevance']:.3f}, CatDiv: {breakdown['category_diversity']:.3f}, "
              f"Nov: {breakdown['novelty']:.3f}")
    
    # Analysis
    print(f"\n💡 KEY IMPROVEMENTS:")
    print("   ✅ Category coverage ensures diverse recommendation types")
    print("   ✅ Novelty scoring promotes discovery of rare/unique items")
    print("   ✅ Multi-component scoring provides better balance")

def test_serendipity_scenarios():
    """Test different serendipity scenarios."""
    
    print("\n🌟 SERENDIPITY TESTING")
    print("=" * 60)
    
    recommender = create_rich_dataset()
    recommender.build_graph()
    recommender.generate_embeddings()
    
    scenarios = [
        ("Pure Relevance", {"w_relevance": 0.8, "w_diversity": 0.1, "w_novelty": 0.1}),
        ("Balanced Discovery", {"w_relevance": 0.4, "w_diversity": 0.4, "w_novelty": 0.2}),
        ("High Serendipity", {"w_relevance": 0.2, "w_diversity": 0.5, "w_novelty": 0.3}),
        ("Pure Exploration", {"w_relevance": 0.1, "w_diversity": 0.4, "w_novelty": 0.5}),
    ]
    
    user_id = "book_user"
    
    for scenario_name, weights in scenarios:
        print(f"\n📖 {scenario_name} Configuration")
        print(f"   Weights: {weights}")
        print("-" * 30)
        
        recs = recommender.recommend_enhanced(user_id, 3, **weights)
        
        for i, (item_id, score, breakdown) in enumerate(recs, 1):
            item_attrs = recommender.item_attributes.get(item_id, set())
            print(f"  {i}. {item_id} ({list(item_attrs)})")
            print(f"     Score: {score:.3f} | Nov: {breakdown['novelty']:.3f}")

def demonstrate_category_coverage():
    """Demonstrate category coverage diversity."""
    
    import numpy as np
    
    print("\n📊 CATEGORY COVERAGE DEMONSTRATION")
    print("=" * 60)
    
    recommender = create_rich_dataset()
    recommender.build_graph()
    recommender.generate_embeddings()
    
    user_id = "diverse_user"
    
    # Test different list compositions
    test_lists = [
        (["laptop", "smartphone", "tablet"], "Tech-Only List"),
        (["laptop", "fiction_novel", "running_shoes"], "Diverse Categories"),
        (["vintage_record", "telescope", "calligraphy_set"], "Novel Items"),
    ]
    
    print(f"Testing category coverage for {user_id}:")
    print(f"User's categories: {list(recommender.category_distribution.get(user_id, {}).keys())}")
    
    for item_list, description in test_lists:
        coverage = recommender.compute_category_coverage_diversity(item_list, user_id)
        intra_div = recommender.compute_intra_list_diversity(item_list)
        avg_novelty = np.mean([recommender.compute_novelty_score(item) for item in item_list])
        
        print(f"\n{description}: {item_list}")
        print(f"  📊 Category Coverage: {coverage:.3f}")
        print(f"  🔄 Intra-list Diversity: {intra_div:.3f}")
        print(f"  ⭐ Average Novelty: {avg_novelty:.3f}")

def main():
    """Run the enhanced algorithm demonstration."""
    
    print("🚀 ENHANCED SYNAPSE ALGORITHM DEMONSTRATION")
    print("🎯 Advanced Diversity Metrics for Better Serendipity")
    print("=" * 70)
    
    try:
        # Load imports
        import numpy as np
        
        # Run demonstrations
        compare_algorithms()
        
        # Detailed analysis  
        recommender = create_rich_dataset()
        recommender.build_graph()
        recommender.generate_embeddings()
        
        enhanced_recs = recommender.recommend_enhanced(
            "tech_user", 3, w_relevance=0.4, w_diversity=0.4, w_novelty=0.2
        )
        analyze_recommendations_detailed(recommender, "tech_user", enhanced_recs)
        
        test_serendipity_scenarios()
        demonstrate_category_coverage()
        
        print("\n" + "=" * 70)
        print("✅ ENHANCED ALGORITHM FEATURES DEMONSTRATED!")
        print("=" * 70)
        
        print("\n📋 NEW CAPABILITIES:")
        print("• 🎯 Category Coverage Diversity - ensures variety across item types")
        print("• ⭐ Novelty Scoring - promotes discovery of rare/unique items")
        print("• 🔄 Multi-component Scoring - better balance of objectives")
        print("• 📊 Detailed Score Breakdown - explainable recommendations")
        print("• 🌟 Enhanced Serendipity - configurable exploration vs exploitation")
        
        print("\n🏆 KEY ADVANTAGES:")
        print("• 🔬 Sophisticated algorithm addressing real recommendation challenges")
        print("• 📈 Measurable improvements in recommendation diversity")
        print("• 🎯 Clear business value for avoiding filter bubbles")
        print("• 🛠️ Configurable for different use cases and user preferences")
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()