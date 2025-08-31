"""
Synapse Recommendation Algorithm - Lightweight Version

A lightweight implementation that can run without heavy dependencies.
Uses simple random walk embeddings instead of Node2Vec for immediate testing.
"""

import numpy as np
import random
from collections import defaultdict, Counter
import json

class LightweightSynapseRecommender:
    """
    A lightweight version of the Synapse recommender that works without heavy dependencies.
    
    Uses simple random walks and matrix operations instead of Node2Vec.
    """
    
    def __init__(self, embedding_dim=64, walk_length=20, num_walks=5):
        """
        Initialize the lightweight Synapse recommender.
        
        Args:
            embedding_dim (int): Dimension of the node embeddings
            walk_length (int): Length of the random walks
            num_walks (int): Number of random walks per node
        """
        self.embedding_dim = embedding_dim
        self.walk_length = walk_length
        self.num_walks = num_walks
        
        # Data structures
        self.users = set()
        self.items = set()
        self.attributes = set()
        self.user_items = {}  # user_id -> set of liked item_ids
        self.item_attributes = {}  # item_id -> set of attributes
        
        # Graph representation
        self.adjacency = defaultdict(set)  # node -> set of neighbors
        self.node_to_id = {}  # node_name -> numeric_id
        self.id_to_node = {}  # numeric_id -> node_name
        
        # Embeddings
        self.embeddings = {}
        self.user_vectors = {}
        
        # Advanced diversity metrics
        self.item_popularity = {}  # item_id -> popularity score
        self.category_distribution = {}  # user_id -> {category: count}
        self.global_category_stats = {}  # category -> frequency across all users
    
    def add_user_item_interaction(self, user_id, item_id):
        """Add a user-item interaction (user likes item)."""
        self.users.add(user_id)
        self.items.add(item_id)
        
        if user_id not in self.user_items:
            self.user_items[user_id] = set()
        self.user_items[user_id].add(item_id)
    
    def add_item_attributes(self, item_id, attributes_list):
        """Add attributes (genres, tags) for an item."""
        self.items.add(item_id)
        self.attributes.update(attributes_list)
        
        if item_id not in self.item_attributes:
            self.item_attributes[item_id] = set()
        self.item_attributes[item_id].update(attributes_list)
    
    def build_graph(self):
        """
        Construct the heterogeneous graph with users, items, and attributes.
        """
        # Create node mappings
        all_nodes = []
        
        # Add all nodes with prefixes
        for user in self.users:
            all_nodes.append(f"user_{user}")
        for item in self.items:
            all_nodes.append(f"item_{item}")
        for attr in self.attributes:
            all_nodes.append(f"attr_{attr}")
        
        # Create node-to-id mappings
        for i, node in enumerate(all_nodes):
            self.node_to_id[node] = i
            self.id_to_node[i] = node
        
        # Build adjacency list
        # Add user-item edges
        for user_id, liked_items in self.user_items.items():
            user_node = f"user_{user_id}"
            for item_id in liked_items:
                item_node = f"item_{item_id}"
                self.adjacency[user_node].add(item_node)
                self.adjacency[item_node].add(user_node)
        
        # Add item-attribute edges
        for item_id, attrs in self.item_attributes.items():
            item_node = f"item_{item_id}"
            for attr in attrs:
                attr_node = f"attr_{attr}"
                self.adjacency[item_node].add(attr_node)
                self.adjacency[attr_node].add(item_node)
        
        print(f"Graph built with {len(all_nodes)} nodes and {sum(len(neighbors) for neighbors in self.adjacency.values()) // 2} edges")
    
    def random_walk(self, start_node):
        """Generate a random walk starting from a node."""
        walk = [start_node]
        current = start_node
        
        for _ in range(self.walk_length - 1):
            neighbors = list(self.adjacency.get(current, []))
            if not neighbors:
                break
            current = random.choice(neighbors)
            walk.append(current)
        
        return walk
    
    def generate_embeddings(self):
        """
        Generate embeddings using simple random walk co-occurrence.
        """
        # Collect all walks
        all_walks = []
        for node in self.node_to_id.keys():
            for _ in range(self.num_walks):
                walk = self.random_walk(node)
                all_walks.append(walk)
        
        # Build co-occurrence matrix
        vocab_size = len(self.node_to_id)
        cooccurrence = np.zeros((vocab_size, vocab_size))
        
        # Count co-occurrences within windows
        window_size = 5
        for walk in all_walks:
            for i, node in enumerate(walk):
                node_id = self.node_to_id[node]
                # Look at context window
                start = max(0, i - window_size)
                end = min(len(walk), i + window_size + 1)
                for j in range(start, end):
                    if i != j:
                        context_node_id = self.node_to_id[walk[j]]
                        cooccurrence[node_id][context_node_id] += 1
        
        # Simple matrix factorization (SVD)
        # Add small constant to avoid numerical issues
        cooccurrence += 1e-6
        
        # Use SVD to get embeddings
        try:
            U, s, Vt = np.linalg.svd(cooccurrence, full_matrices=False)
            # Take top embedding_dim dimensions
            embeddings_matrix = U[:, :self.embedding_dim] * np.sqrt(s[:self.embedding_dim])
        except:
            # Fallback to random embeddings if SVD fails
            embeddings_matrix = np.random.normal(0, 0.1, (vocab_size, self.embedding_dim))
        
        # Store embeddings
        for node, node_id in self.node_to_id.items():
            self.embeddings[node] = embeddings_matrix[node_id]
        
        # Generate user vectors as average of liked items' embeddings
        for user_id in self.users:
            if user_id in self.user_items and self.user_items[user_id]:
                liked_item_embeddings = []
                for item_id in self.user_items[user_id]:
                    item_key = f"item_{item_id}"
                    if item_key in self.embeddings:
                        liked_item_embeddings.append(self.embeddings[item_key])
                
                if liked_item_embeddings:
                    # Average and normalize
                    user_vector = np.mean(liked_item_embeddings, axis=0)
                    norm = np.linalg.norm(user_vector)
                    if norm > 0:
                        user_vector = user_vector / norm
                    self.user_vectors[user_id] = user_vector
                else:
                    self.user_vectors[user_id] = np.random.normal(0, 0.1, self.embedding_dim)
            else:
                self.user_vectors[user_id] = np.random.normal(0, 0.1, self.embedding_dim)
        
        print(f"Generated embeddings for {len(self.embeddings)} nodes")
        
        # Compute advanced diversity statistics
        self.compute_item_popularity()
        self.compute_category_statistics()
        print(f"Computed advanced diversity metrics for enhanced serendipity")
    
    def cosine_similarity(self, vec1, vec2):
        """Compute cosine similarity between two vectors."""
        if len(vec1) == 0 or len(vec2) == 0:
            return 0.0
        
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def compute_relevance_score(self, user_id, item_id):
        """
        Compute relevance score using cosine similarity between user and item vectors.
        """
        if user_id not in self.user_vectors:
            return 0.0
        
        item_key = f"item_{item_id}"
        if item_key not in self.embeddings:
            return 0.0
        
        user_vector = self.user_vectors[user_id]
        item_vector = self.embeddings[item_key]
        
        # Compute cosine similarity
        similarity = self.cosine_similarity(user_vector, item_vector)
        
        # Normalize to [0, 1] range
        return (similarity + 1) / 2
    
    def euclidean_distance(self, vec1, vec2):
        """Compute Euclidean distance between two vectors."""
        return np.linalg.norm(vec1 - vec2)
    
    def compute_item_popularity(self):
        """
        Compute popularity scores for all items based on interaction frequency.
        Higher score = more popular item (lower novelty)
        """
        item_counts = {}
        total_interactions = 0
        
        # Count interactions per item
        for user_items in self.user_items.values():
            for item_id in user_items:
                item_counts[item_id] = item_counts.get(item_id, 0) + 1
                total_interactions += 1
        
        # Normalize to get popularity scores
        for item_id in self.items:
            count = item_counts.get(item_id, 0)
            self.item_popularity[item_id] = count / max(total_interactions, 1)
    
    def compute_category_statistics(self):
        """
        Compute category distribution statistics for users and globally.
        """
        # Compute user category preferences
        for user_id, user_items in self.user_items.items():
            category_counts = {}
            total_items = len(user_items)
            
            for item_id in user_items:
                item_attrs = self.item_attributes.get(item_id, set())
                for attr in item_attrs:
                    category_counts[attr] = category_counts.get(attr, 0) + 1
            
            # Normalize to get distribution
            if total_items > 0:
                self.category_distribution[user_id] = {
                    cat: count / total_items for cat, count in category_counts.items()
                }
            else:
                self.category_distribution[user_id] = {}
        
        # Compute global category statistics
        global_counts = {}
        total_global = 0
        
        for item_attrs in self.item_attributes.values():
            for attr in item_attrs:
                global_counts[attr] = global_counts.get(attr, 0) + 1
                total_global += 1
        
        if total_global > 0:
            self.global_category_stats = {
                cat: count / total_global for cat, count in global_counts.items()
            }
    
    def compute_novelty_score(self, item_id):
        """
        Compute novelty score for an item.
        Higher score = more novel (less popular) item.
        """
        popularity = self.item_popularity.get(item_id, 0)
        # Novelty is inverse of popularity (with small epsilon to avoid division by zero)
        novelty = 1.0 / (popularity + 1e-6)
        # Normalize to [0, 1] range using log scaling
        return min(1.0, np.log(novelty + 1) / np.log(1e6 + 1))
    
    def compute_category_coverage_diversity(self, item_list, user_id):
        """
        Compute category coverage diversity.
        Measures how well the recommendation list covers different categories.
        """
        if not item_list:
            return 0.0
        
        # Get categories covered by the recommendation list
        covered_categories = set()
        for item_id in item_list:
            item_attrs = self.item_attributes.get(item_id, set())
            covered_categories.update(item_attrs)
        
        if not covered_categories:
            return 0.0
        
        # Get user's historical category preferences
        user_categories = set()
        if user_id in self.category_distribution:
            user_categories = set(self.category_distribution[user_id].keys())
        
        # If user has no history, use global categories
        if not user_categories:
            user_categories = set(self.global_category_stats.keys())
        
        if not user_categories:
            return 0.0
        
        # Calculate coverage as ratio of covered categories to total available
        coverage_ratio = len(covered_categories) / len(user_categories)
        
        # Add bonus for discovering new categories (not in user's history)
        if user_id in self.category_distribution:
            user_cats = set(self.category_distribution[user_id].keys())
            new_categories = covered_categories - user_cats
            exploration_bonus = len(new_categories) / max(len(covered_categories), 1)
        else:
            exploration_bonus = 0.5  # Moderate bonus for new users
        
        # Combine coverage and exploration (weighted)
        total_diversity = 0.7 * coverage_ratio + 0.3 * exploration_bonus
        return min(1.0, total_diversity)
    
    def compute_intra_list_diversity(self, item_list):
        """
        Compute intra-list diversity as mean pairwise distance in embedding space.
        Enhanced version of the original diversity metric.
        """
        if len(item_list) <= 1:
            return 0.0
        
        vectors = []
        for item_id in item_list:
            item_key = f"item_{item_id}"
            if item_key in self.embeddings:
                vectors.append(self.embeddings[item_key])
        
        if len(vectors) <= 1:
            return 0.0
        
        # Compute pairwise distances
        distances = []
        for i in range(len(vectors)):
            for j in range(i + 1, len(vectors)):
                dist = self.euclidean_distance(vectors[i], vectors[j])
                distances.append(dist)
        
        return np.mean(distances) if distances else 0.0
    
    def compute_advanced_diversity_score(self, item_list, user_id):
        """
        Compute advanced diversity score combining multiple diversity metrics.
        
        Args:
            item_list: List of item IDs
            user_id: User identifier
            
        Returns:
            float: Combined diversity score
        """
        if not item_list:
            return 0.0
        
        # 1. Intra-list diversity (embedding space distances)
        intra_diversity = self.compute_intra_list_diversity(item_list)
        
        # 2. Category coverage diversity
        category_diversity = self.compute_category_coverage_diversity(item_list, user_id)
        
        # 3. Average novelty score
        novelty_scores = [self.compute_novelty_score(item_id) for item_id in item_list]
        avg_novelty = np.mean(novelty_scores) if novelty_scores else 0.0
        
        # Combine metrics with weights
        # 40% intra-list diversity, 35% category coverage, 25% novelty
        combined_diversity = (
            0.40 * intra_diversity +
            0.35 * category_diversity +
            0.25 * avg_novelty
        )
        
        return combined_diversity
    
    def compute_diversity_score(self, item_list):
        """
        Backward compatibility wrapper for the original diversity score.
        Uses intra-list diversity for simple cases.
        """
        return self.compute_intra_list_diversity(item_list)
    
    def compute_final_score(self, user_id, candidate_item, current_recommendations, w1, w2):
        """
        Compute the final score combining relevance and advanced diversity.
        """
        relevance = self.compute_relevance_score(user_id, candidate_item)
        
        # Compute advanced diversity if we add this item to current recommendations
        test_list = current_recommendations + [candidate_item]
        diversity = self.compute_advanced_diversity_score(test_list, user_id)
        
        return w1 * relevance + w2 * diversity
    
    def compute_enhanced_final_score(self, user_id, candidate_item, current_recommendations, 
                                   w_relevance=0.5, w_diversity=0.3, w_novelty=0.2):
        """
        Enhanced scoring function with separate novelty component.
        
        Args:
            user_id: User identifier
            candidate_item: Candidate item to evaluate
            current_recommendations: List of currently selected items
            w_relevance: Weight for relevance score
            w_diversity: Weight for diversity score  
            w_novelty: Weight for novelty score
            
        Returns:
            float: Enhanced combined score
        """
        # 1. Relevance score
        relevance = self.compute_relevance_score(user_id, candidate_item)
        
        # 2. Diversity score (category coverage + intra-list)
        test_list = current_recommendations + [candidate_item]
        category_diversity = self.compute_category_coverage_diversity(test_list, user_id)
        intra_diversity = self.compute_intra_list_diversity(test_list)
        combined_diversity = 0.6 * category_diversity + 0.4 * intra_diversity
        
        # 3. Novelty score for this specific item
        novelty = self.compute_novelty_score(candidate_item)
        
        # Combine all components
        final_score = (
            w_relevance * relevance +
            w_diversity * combined_diversity +
            w_novelty * novelty
        )
        
        return final_score
    
    def recommend(self, user_id, K, w1=0.7, w2=0.3):
        """
        Generate top-K recommendations for a user using greedy selection.
        
        Args:
            user_id: User identifier
            K: Number of recommendations to return
            w1: Weight for relevance score (default: 0.7)
            w2: Weight for diversity score (default: 0.3)
            
        Returns:
            list: List of tuples (item_id, final_score) sorted by score descending
        """
        if user_id not in self.users:
            print(f"Warning: User {user_id} not found in training data")
            return []
        
        # Get candidate items (unseen by the user)
        seen_items = self.user_items.get(user_id, set())
        candidate_items = [item for item in self.items if item not in seen_items]
        
        if not candidate_items:
            print(f"No unseen items available for user {user_id}")
            return []
        
        recommendations = []
        current_items = []
        
        # Greedy selection
        for _ in range(min(K, len(candidate_items))):
            best_item = None
            best_score = -float('inf')
            
            for candidate in candidate_items:
                if candidate not in current_items:
                    score = self.compute_final_score(user_id, candidate, current_items, w1, w2)
                    if score > best_score:
                        best_score = score
                        best_item = candidate
            
            if best_item is not None:
                recommendations.append((best_item, best_score))
                current_items.append(best_item)
        
        return recommendations
    
    def recommend_enhanced(self, user_id, K, w_relevance=0.5, w_diversity=0.3, w_novelty=0.2):
        """
        Enhanced recommendation function using advanced diversity metrics.
        
        Args:
            user_id: User identifier
            K: Number of recommendations to return
            w_relevance: Weight for relevance score (default: 0.5)
            w_diversity: Weight for diversity score (default: 0.3) 
            w_novelty: Weight for novelty score (default: 0.2)
            
        Returns:
            list: List of tuples (item_id, final_score, score_breakdown) sorted by score descending
        """
        if user_id not in self.users:
            print(f"Warning: User {user_id} not found in training data")
            return []
        
        # Get candidate items (unseen by the user)
        seen_items = self.user_items.get(user_id, set())
        candidate_items = [item for item in self.items if item not in seen_items]
        
        if not candidate_items:
            print(f"No unseen items available for user {user_id}")
            return []
        
        recommendations = []
        current_items = []
        
        # Greedy selection with enhanced scoring
        for _ in range(min(K, len(candidate_items))):
            best_item = None
            best_score = -float('inf')
            best_breakdown = None
            
            for candidate in candidate_items:
                if candidate not in current_items:
                    score = self.compute_enhanced_final_score(
                        user_id, candidate, current_items, w_relevance, w_diversity, w_novelty
                    )
                    
                    if score > best_score:
                        best_score = score
                        best_item = candidate
                        
                        # Compute score breakdown for analysis
                        relevance = self.compute_relevance_score(user_id, candidate)
                        test_list = current_items + [candidate]
                        category_div = self.compute_category_coverage_diversity(test_list, user_id)
                        intra_div = self.compute_intra_list_diversity(test_list)
                        novelty = self.compute_novelty_score(candidate)
                        
                        best_breakdown = {
                            'relevance': relevance,
                            'category_diversity': category_div,
                            'intra_diversity': intra_div,
                            'novelty': novelty,
                            'total': best_score
                        }
            
            if best_item is not None:
                recommendations.append((best_item, best_score, best_breakdown))
                current_items.append(best_item)
        
        return recommendations
    
    def save_model(self, filepath):
        """Save the trained model to a file."""
        model_data = {
            'user_items': {k: list(v) for k, v in self.user_items.items()},
            'item_attributes': {k: list(v) for k, v in self.item_attributes.items()},
            'embeddings': {k: v.tolist() for k, v in self.embeddings.items()},
            'user_vectors': {k: v.tolist() for k, v in self.user_vectors.items()},
            'config': {
                'embedding_dim': self.embedding_dim,
                'walk_length': self.walk_length,
                'num_walks': self.num_walks
            }
        }
        
        with open(filepath, 'w') as f:
            json.dump(model_data, f, indent=2)
        
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load a trained model from a file."""
        with open(filepath, 'r') as f:
            model_data = json.load(f)
        
        # Restore data
        self.user_items = {k: set(v) for k, v in model_data['user_items'].items()}
        self.item_attributes = {k: set(v) for k, v in model_data['item_attributes'].items()}
        self.embeddings = {k: np.array(v) for k, v in model_data['embeddings'].items()}
        self.user_vectors = {k: np.array(v) for k, v in model_data['user_vectors'].items()}
        
        # Restore sets
        self.users = set(self.user_items.keys())
        self.items = set(self.item_attributes.keys())
        self.attributes = set()
        for attrs in self.item_attributes.values():
            self.attributes.update(attrs)
        
        # Restore config
        config = model_data['config']
        self.embedding_dim = config['embedding_dim']
        self.walk_length = config['walk_length']
        self.num_walks = config['num_walks']
        
        print(f"Model loaded from {filepath}")

def load_sample_data(recommender):
    """
    Load sample data for testing the recommendation algorithm.
    """
    # Sample users and their liked items
    user_interactions = [
        (1, 'movie_1'), (1, 'movie_2'), (1, 'movie_5'),
        (2, 'movie_2'), (2, 'movie_3'), (2, 'movie_4'),
        (3, 'movie_1'), (3, 'movie_4'), (3, 'movie_6'),
        (4, 'movie_3'), (4, 'movie_5'), (4, 'movie_7'),
        (5, 'movie_6'), (5, 'movie_7'), (5, 'movie_8'),
    ]
    
    # Sample item attributes (genres, tags)
    item_metadata = {
        'movie_1': ['action', 'thriller', 'blockbuster'],
        'movie_2': ['comedy', 'family', 'light'],
        'movie_3': ['drama', 'emotional', 'award_winning'],
        'movie_4': ['action', 'sci_fi', 'futuristic'],
        'movie_5': ['thriller', 'mystery', 'suspense'],
        'movie_6': ['comedy', 'romantic', 'feel_good'],
        'movie_7': ['drama', 'historical', 'biographical'],
        'movie_8': ['sci_fi', 'adventure', 'epic'],
        'movie_9': ['horror', 'supernatural', 'dark'],
        'movie_10': ['documentary', 'educational', 'informative'],
    }
    
    # Add interactions
    for user_id, item_id in user_interactions:
        recommender.add_user_item_interaction(user_id, item_id)
    
    # Add item attributes
    for item_id, attributes in item_metadata.items():
        recommender.add_item_attributes(item_id, attributes)
    
    print("Sample data loaded successfully")

if __name__ == "__main__":
    # Example usage
    print("Initializing Lightweight Synapse Recommender...")
    recommender = LightweightSynapseRecommender(embedding_dim=32, walk_length=15, num_walks=3)
    
    # Load sample data
    load_sample_data(recommender)
    
    # Build graph and generate embeddings
    print("Building graph...")
    recommender.build_graph()
    
    print("Generating embeddings...")
    recommender.generate_embeddings()
    
    # Generate recommendations
    print("\nGenerating recommendations...")
    user_id = 1
    K = 5
    w1, w2 = 0.7, 0.3
    
    recommendations = recommender.recommend(user_id, K, w1, w2)
    
    print(f"\nTop-{K} recommendations for user {user_id}:")
    for i, (item_id, score) in enumerate(recommendations, 1):
        print(f"{i}. {item_id} (score: {score:.4f})")
    
    # Test different weight combinations
    print("\n" + "="*50)
    print("TESTING DIFFERENT WEIGHT COMBINATIONS")
    print("="*50)
    
    weight_combinations = [
        (1.0, 0.0),  # Pure relevance
        (0.7, 0.3),  # Balanced
        (0.5, 0.5),  # Equal
        (0.3, 0.7),  # Diversity-focused
    ]
    
    for w1, w2 in weight_combinations:
        print(f"\nWeights: Relevance={w1}, Diversity={w2}")
        recommendations = recommender.recommend(user_id, 3, w1, w2)
        for i, (item_id, score) in enumerate(recommendations, 1):
            print(f"  {i}. {item_id} (score: {score:.4f})")