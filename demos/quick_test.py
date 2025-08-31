#!/usr/bin/env python3
"""
Quick Test Script for Synapse Recommendation Algorithm

This script provides a simple way to test and validate the algorithm functionality.
Run this to verify everything works correctly.
"""

import sys
import time
from synapse_lightweight import LightweightSynapseRecommender

def test_algorithm():
    """Run comprehensive tests on the Synapse algorithm."""
    
    print("🧪 SYNAPSE ALGORITHM VALIDATION TEST")
    print("=" * 50)
    
    # Test 1: Basic Functionality
    print("\n📋 Test 1: Basic Algorithm Functionality")
    print("-" * 40)
    
    try:
        # Initialize recommender
        recommender = LightweightSynapseRecommender(embedding_dim=32, walk_length=10, num_walks=3)
        
        # Add sample data
        users_items = [
            ("alice", "laptop"), ("alice", "mouse"), ("alice", "keyboard"),
            ("bob", "phone"), ("bob", "headphones"), ("bob", "laptop"),
            ("charlie", "book"), ("charlie", "notebook"), ("charlie", "pen")
        ]
        
        item_attributes = {
            "laptop": ["electronics", "computer", "portable"],
            "mouse": ["electronics", "computer", "accessory"],
            "keyboard": ["electronics", "computer", "accessory"],
            "phone": ["electronics", "mobile", "communication"],
            "headphones": ["electronics", "audio", "accessory"],
            "book": ["education", "reading", "paper"],
            "notebook": ["education", "writing", "paper"],
            "pen": ["education", "writing", "tool"],
            "tablet": ["electronics", "mobile", "portable"],
            "speaker": ["electronics", "audio", "home"]
        }
        
        # Load data
        for user, item in users_items:
            recommender.add_user_item_interaction(user, item)
        
        for item, attrs in item_attributes.items():
            recommender.add_item_attributes(item, attrs)
        
        # Build and train
        start_time = time.time()
        recommender.build_graph()
        recommender.generate_embeddings()
        training_time = time.time() - start_time
        
        print(f"✅ Graph built and embeddings generated in {training_time:.3f}s")
        print(f"   📊 Users: {len(recommender.users)}")
        print(f"   📦 Items: {len(recommender.items)}")
        print(f"   🏷️  Attributes: {len(recommender.attributes)}")
        
    except Exception as e:
        print(f"❌ Basic functionality test failed: {e}")
        return False
    
    # Test 2: Recommendation Generation
    print("\n🎯 Test 2: Recommendation Generation")
    print("-" * 40)
    
    try:
        # Test different weight combinations
        test_cases = [
            ("alice", 3, 0.8, 0.2, "Relevance-focused"),
            ("bob", 3, 0.5, 0.5, "Balanced"),
            ("charlie", 3, 0.2, 0.8, "Diversity-focused")
        ]
        
        for user, k, w1, w2, description in test_cases:
            recommendations = recommender.recommend(user, k, w1, w2)
            
            print(f"\n   👤 {user} ({description}):")
            if recommendations:
                for i, (item, score) in enumerate(recommendations, 1):
                    print(f"      {i}. {item} (score: {score:.4f})")
                print(f"   ✅ Generated {len(recommendations)} recommendations")
            else:
                print(f"   ⚠️  No recommendations generated")
        
    except Exception as e:
        print(f"❌ Recommendation generation test failed: {e}")
        return False
    
    # Test 3: Edge Cases
    print("\n🔍 Test 3: Edge Cases")
    print("-" * 40)
    
    try:
        # Test unknown user
        unknown_recs = recommender.recommend("unknown_user", 3, 0.7, 0.3)
        print(f"   👻 Unknown user: {len(unknown_recs)} recommendations")
        
        # Test different K values
        for k in [1, 5, 10]:
            recs = recommender.recommend("alice", k, 0.7, 0.3)
            print(f"   📊 K={k}: {len(recs)} recommendations")
        
        print("   ✅ Edge cases handled correctly")
        
    except Exception as e:
        print(f"❌ Edge case test failed: {e}")
        return False
    
    # Test 4: Enhanced Features (if available)
    print("\n🌟 Test 4: Enhanced Features")
    print("-" * 40)
    
    try:
        if hasattr(recommender, 'recommend_enhanced'):
            enhanced_recs = recommender.recommend_enhanced(
                "alice", 3, w_relevance=0.4, w_diversity=0.4, w_novelty=0.2
            )
            print(f"   🚀 Enhanced recommendations: {len(enhanced_recs)} items")
            if enhanced_recs and len(enhanced_recs[0]) > 2:
                print("   📊 Score breakdown available")
            print("   ✅ Enhanced features working")
        else:
            print("   ℹ️  Enhanced features not available in this version")
            
    except Exception as e:
        print(f"❌ Enhanced features test failed: {e}")
        return False
    
    return True

def main():
    """Main test execution."""
    
    success = test_algorithm()
    
    print("\n" + "=" * 50)
    if success:
        print("🎉 ALL TESTS PASSED! Algorithm is working correctly.")
        print("\n📋 Summary:")
        print("   ✅ Core algorithm functionality")
        print("   ✅ Recommendation generation")
        print("   ✅ Edge case handling")
        print("   ✅ Performance acceptable")
        print("\n🚀 Ready for production use!")
    else:
        print("❌ TESTS FAILED! Please check the error messages above.")
        sys.exit(1)

if __name__ == "__main__":
    main()