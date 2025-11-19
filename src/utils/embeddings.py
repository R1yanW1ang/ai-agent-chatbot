"""
Embedding utilities for semantic search.
Converts text into vector representations for similarity matching.
"""

import logging
from typing import List
import numpy as np
from langchain_openai import OpenAIEmbeddings

logger = logging.getLogger(__name__)


class EmbeddingManager:
    """
    Manages text embeddings for semantic search using OpenAI.
    """
    
    def __init__(self, provider: str = "openai", api_key: str = None):
        """
        Initialize embedding manager with OpenAI.
        
        Args:
            provider: Kept for compatibility (always uses OpenAI)
            api_key: OpenAI API key
        """
        self.provider = "openai"
        self.embeddings = OpenAIEmbeddings(
            openai_api_key=api_key,
            model="text-embedding-3-small"  # Faster, cheaper
        )
        logger.info("Embedding manager initialized with OpenAI")
    
    def embed_text(self, text: str) -> List[float]:
        """
        Convert a single text string to embedding vector.
        
        Args:
            text: Text to embed
            
        Returns:
            List of floats representing the embedding vector
        """
        try:
            embedding = self.embeddings.embed_query(text)
            return embedding
        except Exception as e:
            logger.error(f"Error embedding text: {str(e)}")
            raise
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Convert multiple texts to embedding vectors (batch operation).
        
        Args:
            texts: List of texts to embed
            
        Returns:
            List of embedding vectors
        """
        try:
            embeddings = self.embeddings.embed_documents(texts)
            return embeddings
        except Exception as e:
            logger.error(f"Error embedding documents: {str(e)}")
            raise
    
    @staticmethod
    def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
        """
        Calculate cosine similarity between two vectors.
        
        Args:
            vec1: First vector
            vec2: Second vector
            
        Returns:
            Similarity score between 0 and 1 (1 = identical, 0 = completely different)
        """
        # Convert to numpy arrays
        v1 = np.array(vec1)
        v2 = np.array(vec2)
        
        # Calculate cosine similarity
        dot_product = np.dot(v1, v2)
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        similarity = dot_product / (norm1 * norm2)
        
        # Ensure result is between 0 and 1
        return max(0.0, min(1.0, float(similarity)))
    
    def find_most_similar(
        self,
        query: str,
        candidates: List[str],
        top_k: int = 3
    ) -> List[tuple]:
        """
        Find most similar texts to a query.
        
        Args:
            query: Query text
            candidates: List of candidate texts to compare against
            top_k: Number of top results to return
            
        Returns:
            List of tuples: (index, similarity_score, text)
            Sorted by similarity (highest first)
        """
        # Embed query
        query_embedding = self.embed_text(query)
        
        # Embed all candidates
        candidate_embeddings = self.embed_documents(candidates)
        
        # Calculate similarities
        similarities = []
        for idx, (candidate, candidate_embedding) in enumerate(
            zip(candidates, candidate_embeddings)
        ):
            similarity = self.cosine_similarity(query_embedding, candidate_embedding)
            similarities.append((idx, similarity, candidate))
        
        # Sort by similarity (descending)
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        # Return top k
        return similarities[:top_k]

