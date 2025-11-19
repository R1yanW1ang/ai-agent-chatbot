"""
Main entry point for the Customer Support AI Agent.
Demonstrates basic usage of the agent with example tickets.
"""

import logging
from src.core.agent import CustomerSupportAgent

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def print_response(result: dict):
    """Pretty print the agent's response."""
    print("\n" + "="*80)
    print(f"SESSION: {result['session_id']}")
    print(f"SOURCE: {result.get('source', 'unknown').upper()}")
    
    # Phase 2: Show confidence if from FAQ
    if result.get('source') == 'faq':
        confidence = result['metadata'].get('confidence', 0)
        faq_id = result['metadata'].get('faq_id', 'unknown')
        category = result['metadata'].get('category', 'unknown')
        print(f"CONFIDENCE: {confidence:.1%}")
        print(f"FAQ ID: {faq_id}")
        print(f"CATEGORY: {category}")
    
    print("="*80)
    print(f"\n RESPONSE:\n{result['response']}")
    print("\n" + "="*80 + "\n")


def main():
    """Run example demonstrations of the agent."""
    
    print("\n" + "Customer Support AI Agent - Phase 1 & 2 Demo".center(80))
    print("="*80 + "\n")
    
    # Initialize the agent
    logger.info("Initializing Customer Support Agent...")
    agent = CustomerSupportAgent()
    
    # Health check
    print("Running health check...")
    health = agent.health_check()
    print(f"[OK] Agent Status: {health['status']}")
    print(f"[OK] Provider: {health['provider']}")
    print(f"[OK] Model: {health['model']}\n")
    
    # Example chat messages to demonstrate the agent
    # Phase 2: Mix of FAQ-matchable and unique questions
    example_messages = [
        # This should match FAQ (password reset)
        "I forgot my password and can't log in. How do I reset it?",
        
        # This should match FAQ (pricing)
        "Hi, How to change my email address?",
        
        # This is unique - should fall back to LLM
        "I placed an order a week ago (Order #98765) but haven't received it yet. The tracking shows it was delivered but I didn't get anything. What should I do?",
        
        # This should match FAQ (slow performance)
        "The application is taking forever to load. It's been really slow for the past few days. Is there something wrong?"
    ]
    
    # Process each example message
    for i, message in enumerate(example_messages, 1):
        print(f"\n{' Chat Message ' + str(i) + '/' + str(len(example_messages)) + ' ':=^80}\n")
        print(f" Customer: {message}\n")
        
        result = agent.process_chat(message)
        print_response(result)
        
        # Add a separator between examples
        if i < len(example_messages):
            input("Press Enter for next message...")
    
    print("\n[OK] Phase 1 & 2 Demo Complete!")
    print("\nKey Features Demonstrated:")
    print("  - Chat-based customer support (live chat optimized)")
    print("  - FAQ auto-response with semantic search (Phase 2)")
    print("  - Confidence scoring and intelligent fallback")
    print("  - Conversational, natural responses")
    print("  - Error handling and logging")
    print("  - Health check functionality")
    print("\nNext Phase: Multi-turn conversations with context\n")


if __name__ == "__main__":
    main()

