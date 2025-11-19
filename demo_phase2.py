"""
Phase 2 Demo: FAQ Auto-Response System
Demonstrates semantic search and confidence scoring.
"""

import logging
from src.core.agent import CustomerSupportAgent
from src.handlers.faq_handler import FAQHandler
from src.core.config import get_settings

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def demo_faq_handler_directly():
    """Demo: Use FAQ handler directly (without full agent)."""
    print("\n" + "="*80)
    print("DEMO 1: FAQ Handler Direct Usage".center(80))
    print("="*80 + "\n")
    
    settings = get_settings()
    api_key = settings.openai_api_key
    
    # Initialize FAQ handler
    faq_handler = FAQHandler(
        faq_file="data/faqs.json",
        embedding_provider="openai",
        api_key=api_key,
        confidence_threshold=0.75  # Lowered from 0.85 for better matching
    )
    
    # Show all categories
    print(f"Available FAQ Categories: {', '.join(faq_handler.get_all_categories())}")
    print(f"Total FAQs: {len(faq_handler.faqs)}\n")
    
    # Test questions
    test_questions = [
        "I can't remember my password, how do I reset it?",
        "What's the cost of your Pro plan?",
        "The app is really slow, what should I do?",
        "How do I cancel my membership?",
        "Can I get a refund for my purchase?"
    ]
    
    for question in test_questions:
        print(f"Question: {question}")
        result = faq_handler.generate_response(question, include_metadata=True)
        
        if result:
            print(f"   [OK] Match Found: {result['faq_id']} ({result['category']})")
            print(f"   Confidence: {result['confidence']:.1%}")
            print(f"   Auto-respond: {'YES' if result['should_auto_respond'] else 'NO (escalate to human)'}")
            print(f"   Matched Question: {result['metadata']['matched_question']}")
        else:
            print("   [X] No match found")
        print()
    
    input("\nPress Enter to continue to next demo...")


def demo_agent_with_faq():
    """Demo: Full agent with FAQ integration."""
    print("\n" + "="*80)
    print("DEMO 2: Full Agent with FAQ Auto-Response".center(80))
    print("="*80 + "\n")
    
    # Initialize agent (FAQ enabled by default)
    agent = CustomerSupportAgent(enable_faq=True)
    
    # Test tickets
    test_tickets = [
        {
            "id": "T-001",
            "customer_email": "user1@example.com",
            "subject": "Forgot password",
            "message": "I need to reset my password but I don't remember it",
            "priority": "high"
        },
        {
            "id": "T-002",
            "customer_email": "user2@example.com",
            "subject": "Subscription question",
            "message": "What happens if I cancel my subscription? Do I get a refund?",
            "priority": "medium"
        },
        {
            "id": "T-003",
            "customer_email": "user3@example.com",
            "subject": "Feature request",
            "message": "I'd love to see dark mode added to the app. Are you planning to add it?",
            "priority": "low"
        }
    ]
    
    for ticket in test_tickets:
        print(f"\n{'='*80}")
        print(f"Ticket: {ticket['id']} - {ticket['subject']}")
        print(f"Priority: {ticket['priority'].upper()}")
        print(f"Message: {ticket['message']}")
        print(f"{'='*80}\n")
        
        result = agent.process_ticket(ticket)
        
        # Show result
        print(f"Response Source: {result['source'].upper()}")
        
        if result['source'] == 'faq':
            print(f"FAQ Match!")
            print(f"   - Confidence: {result['metadata']['confidence']:.1%}")
            print(f"   - FAQ ID: {result['metadata']['faq_id']}")
            print(f"   - Category: {result['metadata']['category']}")
        elif result['source'] == 'llm':
            print(f"LLM Generated (no FAQ match)")
        
        print(f"\n Response Preview:")
        print(f"{result['response'][:200]}...")
        print()
        
        input("Press Enter for next ticket...")


def demo_confidence_threshold():
    """Demo: Show how confidence threshold affects auto-response."""
    print("\n" + "="*80)
    print("DEMO 3: Confidence Threshold Impact".center(80))
    print("="*80 + "\n")
    
    settings = get_settings()
    api_key = settings.openai_api_key
    
    question = "How can I change my email address?"
    
    thresholds = [0.70, 0.85, 0.95]
    
    for threshold in thresholds:
        print(f"\nTesting with threshold: {threshold:.0%}")
        print(f"Question: {question}")
        
        handler = FAQHandler(
            api_key=api_key,
            confidence_threshold=threshold
        )
        
        result = handler.generate_response(question)
        
        if result:
            print(f"   - Confidence: {result['confidence']:.1%}")
            print(f"   - Would auto-respond: {'YES [OK]' if result['should_auto_respond'] else 'NO [X] (human review needed)'}")
        print()


def main():
    """Run all Phase 2 demos."""
    print("\n" + "Phase 2: FAQ Auto-Response System - Interactive Demo".center(80))
    print("="*80)
    print("\nThis demo showcases:")
    print("  - Semantic search for FAQ matching")
    print("  - Confidence scoring (cosine similarity)")
    print("  - Auto-response vs human escalation")
    print("  - Integration with the main agent")
    print("\n" + "="*80)
    
    try:
        # Run demos
        demo_faq_handler_directly()
        demo_agent_with_faq()
        demo_confidence_threshold()
        
        print("\n" + "="*80)
        print("[OK] Phase 2 Demo Complete!".center(80))
        print("="*80)
        print("\nKey Takeaways:")
        print("  - FAQ matching uses embeddings (text -> vectors)")
        print("  - Cosine similarity determines confidence (0-100%)")
        print("  - High confidence (>85%) -> Auto-respond")
        print("  - Low confidence -> Escalate to human or use LLM")
        print("  - Instant responses for common questions")
        print("\nReady for Phase 3: Intelligent Ticket Routing!\n")
        
    except Exception as e:
        print(f"\n[ERROR]: {str(e)}")
        print("\nMake sure you have:")
        print("  1. Set up your .env file with API key")
        print("  2. Installed all dependencies")
        print("  3. data/faqs.json exists")


if __name__ == "__main__":
    main()

