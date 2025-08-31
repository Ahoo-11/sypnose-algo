"""
Synapse Recommendation Algorithm

A recommender system that optimizes for both relevance and serendipity using graph-based embeddings
and greedy selection with diversity scoring.
"""

import numpy as np
import networkx as nx
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from node2vec import Node2Vec
import warnings
warnings.filterwarnings('ignore')

class SynapseRecommender:
    """
    Synapse recommendation algorithm implementation.
    
    This class implements a graph-based recommendation system that balances
    relevance and diversity using Node2Vec embeddings and greedy selection.
    """
    
    def __init__(self, embedding_dim=128, walk_length=80, num_walks=10, workers=1):
        """
        Initialize the Synapse recommender.
        
        Args:
            embedding_dim (int): Dimension of the node embeddings
            walk_length (int): Length of the random walks for Node2Vec
            num_walks (int): Number of random walks per node
            workers (int): Number of parallel workers for Node2Vec
        """
        self.embedding_dim = embedding_dim
        self.walk_length = walk_length
        self.num_walks = num_walks
        self.workers = workers
        
        # Data structures
        self.users = set()
        self.items = set()
        self.attributes = set()
        self.user_items = {}  # user_id -> set of liked item_ids
        self.item_attributes = {}  # item_id -> set of attributes
        
        # Graph and embeddings
        self.graph = None
        self.embeddings = {}
        self.user_vectors = {}
        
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
        
        Creates edges between:
        - Users and items they've liked
        - Items and their attributes (genres, tags)
        """
        self.graph = nx.Graph()
        
        # Add all nodes
        for user in self.users:
            self.graph.add_node(f"user_{user}", node_type='user')
        
        for item in self.items:
            self.graph.add_node(f"item_{item}", node_type='item')
        
        for attr in self.attributes:
            self.graph.add_node(f"attr_{attr}", node_type='attribute')
        
        # Add user-item edges
        for user_id, liked_items in self.user_items.items():
            for item_id in liked_items:
                self.graph.add_edge(f"user_{user_id}", f"item_{item_id}")
        
        # Add item-attribute edges
        for item_id, attrs in self.item_attributes.items():
            for attr in attrs:
                self.graph.add_edge(f"item_{item_id}", f"attr_{attr}")
        
        print(f"Graph built with {self.graph.number_of_nodes()} nodes and {self.graph.number_of_edges()} edges")
    
    def generate_embeddings(self):
        """
        Generate Node2Vec embeddings for all nodes in the graph.
        """
        if self.graph is None:
            raise ValueError("Graph must be built before generating embeddings")
        
        # Initialize Node2Vec
        node2vec = Node2Vec(
            self.graph,
            dimensions=self.embedding_dim,
            walk_length=self.walk_length,
            num_walks=self.num_walks,
            workers=self.workers
        )
        
        # Train the model
        model = node2vec.fit(window=10, min_count=1, batch_words=4)
        
        # Extract embeddings for all nodes
        for node in self.graph.nodes():
            self.embeddings[node] = model.wv[node]
        
        # Generate user vectors as average of liked items' embeddings
        for user_id in self.users:
            if user_id in self.user_items and self.user_items[user_id]:
                liked_item_embeddings = []
                for item_id in self.user_items[user_id]:
                    if f"item_{item_id}" in self.embeddings:
                        liked_item_embeddings.append(self.embeddings[f"item_{item_id}"])
                
                if liked_item_embeddings:
                    # Average the embeddings and normalize
                    user_vector = np.mean(liked_item_embeddings, axis=0)
                    self.user_vectors[user_id] = normalize([user_vector])[0]
                else:
                    # Random vector if no items found
                    self.user_vectors[user_id] = np.random.normal(0, 0.1, self.embedding_dim)
            else:
                # Random vector for users with no interactions
                self.user_vectors[user_id] = np.random.normal(0, 0.1, self.embedding_dim)
        
        print(f"Generated embeddings for {len(self.embeddings)} nodes")
    
    def compute_relevance_score(self, user_id, item_id):
        """
        Compute relevance score using cosine similarity between user and item vectors.
        
        Args:
            user_id: User identifier
            item_id: Item identifier
            
        Returns:
            float: Relevance score between 0 and 1
        """
        if user_id not in self.user_vectors:
            return 0.0
        
        item_key = f"item_{item_id}"
        if item_key not in self.embeddings:
            return 0.0
        
        user_vector = self.user_vectors[user_id].reshape(1, -1)
        item_vector = self.embeddings[item_key].reshape(1, -1)
        
        # Compute cosine similarity
        similarity = cosine_similarity(user_vector, item_vector)[0][0]
        
        # Normalize to [0, 1] range
        return (similarity + 1) / 2
    
    def compute_diversity_score(self, item_list):
        """
        Compute diversity score as mean pairwise distance in embedding space.
        
        Args:
            item_list: List of item IDs
            
        Returns:
            float: Diversity score (higher = more diverse)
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
                # Euclidean distance between normalized vectors
                dist = np.linalg.norm(vectors[i] - vectors[j])
                distances.append(dist)
        
        return np.mean(distances) if distances else 0.0
    
    def compute_final_score(self, user_id, candidate_item, current_recommendations, w1, w2):
        """
        Compute the final score combining relevance and diversity.
        
        Args:
            user_id: User identifier
            candidate_item: Candidate item to evaluate
            current_recommendations: List of currently selected items
            w1: Weight for relevance score
            w2: Weight for diversity score
            
        Returns:
            float: Final combined score
        """
        relevance = self.compute_relevance_score(user_id, candidate_item)
        
        # Compute diversity if we add this item to current recommendations
        test_list = current_recommendations + [candidate_item]
        diversity = self.compute_diversity_score(test_list)
        
        return w1 * relevance + w2 * diversity
    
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
    print("Initializing Synapse Recommender...")
    recommender = SynapseRecommender(embedding_dim=64, walk_length=30, num_walks=5)
    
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