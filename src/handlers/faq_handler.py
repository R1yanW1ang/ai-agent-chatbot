"""
FAQ Handler for automatic response to common questions.
Uses semantic search to match customer questions to FAQ database.
"""

import json
import logging
from typing import Dict, Any, Optional, List
from pathlib import Path

from src.utils.embeddings import EmbeddingManager

logger = logging.getLogger(__name__)


class FAQHandler:
    """
    Handles FAQ matching and auto-response generation.
    Uses semantic search to find relevant FAQs for customer questions.
    """
    
    def __init__(
        self,
        faq_file: str = "data/faqs.json",
        embedding_provider: str = "openai",
        api_key: str = None,
        confidence_threshold: float = 0.85
    ):
        """
        Initialize FAQ handler.
        
        Args:
            faq_file: Path to FAQ JSON file
            embedding_provider: Provider for embeddings ("openai" or "anthropic")
            api_key: API key for embedding provider
            confidence_threshold: Minimum confidence to auto-respond (0.0-1.0)
        """
        self.faq_file = faq_file
        self.confidence_threshold = confidence_threshold
        self.faqs = self._load_faqs()
        
        # Initialize embedding manager
        self.embedding_manager = EmbeddingManager(
            provider=embedding_provider,
            api_key=api_key
        )
        
        # Pre-compute FAQ embeddings for faster matching
        self._faq_embeddings = None
        self._faq_questions = None
        self._precompute_embeddings()
        
        logger.info(
            f"FAQ Handler initialized with {len(self.faqs)} FAQs, "
            f"confidence threshold: {confidence_threshold}"
        )
    
    def _load_faqs(self) -> List[Dict[str, Any]]:
        """
        Load FAQs from JSON file.
        
        Returns:
            List of FAQ dictionaries
        """
        try:
            faq_path = Path(self.faq_file)
            if not faq_path.exists():
                logger.warning(f"FAQ file not found: {self.faq_file}")
                return []
            
            with open(faq_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                faqs = data.get("faqs", [])
                logger.info(f"Loaded {len(faqs)} FAQs from {self.faq_file}")
                return faqs
        except Exception as e:
            logger.error(f"Error loading FAQs: {str(e)}")
            return []
    
    def _precompute_embeddings(self):
        """
        Pre-compute embeddings for all FAQ questions.
        This speeds up matching as we don't need to embed FAQs every time.
        """
        if not self.faqs:
            logger.warning("No FAQs to embed")
            return
        
        try:
            # Extract all questions
            self._faq_questions = [faq["question"] for faq in self.faqs]
            
            # Batch embed all questions
            logger.info(f"Pre-computing embeddings for {len(self._faq_questions)} FAQs...")
            self._faq_embeddings = self.embedding_manager.embed_documents(
                self._faq_questions
            )
            logger.info("FAQ embeddings pre-computed successfully")
        except Exception as e:
            logger.error(f"Error pre-computing embeddings: {str(e)}")
            self._faq_embeddings = None
            self._faq_questions = None
    
    def find_matching_faq(self, question: str) -> Optional[Dict[str, Any]]:
        """
        Find the best matching FAQ for a customer question.
        
        Args:
            question: Customer's question
            
        Returns:
            Dictionary with:
                - faq: The matching FAQ object
                - confidence: Similarity score (0.0-1.0)
                - should_auto_respond: Whether confidence is high enough
            Returns None if no FAQs available or error occurs
        """
        if not self.faqs or not self._faq_embeddings:
            logger.warning("No FAQs available for matching")
            return None
        
        try:
            # Embed the customer question
            question_embedding = self.embedding_manager.embed_text(question)
            
            # Find most similar FAQ
            best_match_idx = -1
            best_confidence = 0.0
            
            for idx, faq_embedding in enumerate(self._faq_embeddings):
                similarity = self.embedding_manager.cosine_similarity(
                    question_embedding,
                    faq_embedding
                )
                
                if similarity > best_confidence:
                    best_confidence = similarity
                    best_match_idx = idx
            
            # Get the matching FAQ
            if best_match_idx >= 0:
                matching_faq = self.faqs[best_match_idx]
                should_auto_respond = best_confidence >= self.confidence_threshold
                
                logger.info(
                    f"FAQ match found: {matching_faq['id']} "
                    f"(confidence: {best_confidence:.2%}, "
                    f"auto-respond: {should_auto_respond})"
                )
                
                return {
                    "faq": matching_faq,
                    "confidence": best_confidence,
                    "should_auto_respond": should_auto_respond,
                    "matched_question": matching_faq["question"]
                }
            
            return None
            
        except Exception as e:
            logger.error(f"Error finding matching FAQ: {str(e)}")
            return None
    
    def generate_response(
        self,
        question: str,
        include_metadata: bool = True
    ) -> Optional[Dict[str, Any]]:
        """
        Generate a response for a customer question.
        
        Args:
            question: Customer's question
            include_metadata: Whether to include matching metadata in response
            
        Returns:
            Dictionary with:
                - response: The FAQ answer (or None if no match)
                - confidence: Similarity score
                - faq_id: ID of matched FAQ
                - category: Category of the FAQ
                - should_auto_respond: Whether to auto-respond
            Returns None if no suitable match found
        """
        match = self.find_matching_faq(question)
        
        if not match:
            return None
        
        faq = match["faq"]
        confidence = match["confidence"]
        should_auto_respond = match["should_auto_respond"]
        
        # Build response
        response = {
            "response": faq["answer"],
            "confidence": confidence,
            "faq_id": faq["id"],
            "category": faq["category"],
            "should_auto_respond": should_auto_respond
        }
        
        if include_metadata:
            response["metadata"] = {
                "matched_question": faq["question"],
                "confidence_percentage": f"{confidence:.1%}",
                "threshold": self.confidence_threshold
            }
        
        return response
    
    def get_faqs_by_category(self, category: str) -> List[Dict[str, Any]]:
        """
        Get all FAQs for a specific category.
        
        Args:
            category: Category name
            
        Returns:
            List of FAQs in that category
        """
        return [faq for faq in self.faqs if faq["category"] == category]
    
    def get_all_categories(self) -> List[str]:
        """
        Get list of all FAQ categories.
        
        Returns:
            List of unique category names
        """
        categories = set(faq["category"] for faq in self.faqs)
        return sorted(list(categories))
    
    def reload_faqs(self):
        """Reload FAQs from file and recompute embeddings."""
        logger.info("Reloading FAQs...")
        self.faqs = self._load_faqs()
        self._precompute_embeddings()
        logger.info("FAQs reloaded successfully")

