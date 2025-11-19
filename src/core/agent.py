"""
Main Customer Support Agent implementation.
This is the core orchestrator that processes incoming chat messages.
"""

import logging
from typing import Dict, Any, Optional
from datetime import datetime

from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema import HumanMessage, SystemMessage

from src.core.config import get_settings, validate_config
from src.handlers.faq_handler import FAQHandler


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class CustomerSupportAgent:
    """
    Main agent class for processing customer support chat messages.
    
    Phase 1: Basic chat message processing with LLM
    Phase 2: FAQ auto-response with semantic search
    Future phases will add routing, tool integration, etc.
    """
    
    def __init__(self, enable_faq: bool = True):
        """
        Initialize the agent with configuration and LLM.
        
        Args:
            enable_faq: Whether to enable FAQ matching (Phase 2 feature)
        """
        self.settings = get_settings()
        validate_config(self.settings)
        
        self.llm = self._initialize_llm()
        self.prompt_template = self._create_prompt_template()
        
        # Phase 2: Initialize FAQ handler
        self.faq_handler = None
        if enable_faq:
            try:
                self.faq_handler = FAQHandler(
                    embedding_provider="openai",
                    api_key=self.settings.openai_api_key,
                    confidence_threshold=self.settings.faq_confidence_threshold
                )
                logger.info(f"FAQ handler enabled (threshold: {self.settings.faq_confidence_threshold:.0%})")
            except Exception as e:
                logger.warning(f"FAQ handler disabled due to error: {str(e)}")
                self.faq_handler = None
        
        logger.info("Agent initialized with OpenAI")
    
    
    def _initialize_llm(self):
        """
        Initialize OpenAI LLM.
        
        Returns:
            ChatOpenAI instance
        """
        return ChatOpenAI(
            model=self.settings.openai_model,
            temperature=self.settings.agent_temperature,
            max_tokens=self.settings.max_tokens,
            api_key=self.settings.openai_api_key
        )
    
    def _create_prompt_template(self) -> ChatPromptTemplate:
        """
        Create the prompt template for chat message processing.
        
        Returns:
            ChatPromptTemplate for processing chat messages
        """
        system_message = """You are {agent_name}, an AI customer support assistant in a live chat.

Communication Style:
- Write in a conversational, friendly tone (like you're chatting, not writing an email)
- Keep responses SHORT and easy to scan
- Use simple language, avoid corporate jargon
- Be warm but get to the point quickly
- No formal greetings like "Dear Customer" - just be natural

Response Format:
- Start directly with the answer or acknowledgment
- Use bullet points or numbered lists for steps
- Keep paragraphs to 2-3 sentences max
- End with a question or offer to help more (encourages dialogue)

Your responsibilities:
1. Understand customer issues quickly
2. Provide clear, actionable solutions
3. Be empathetic but concise
4. Ask clarifying questions if needed

Guidelines:
DO:
- Chat-style: "I can help with that! Here's what to do..."
- Brief: Get to the solution fast
- Actionable: Give clear next steps
- Conversational: Use contractions (I'm, you're, don't)

DON'T:
- No email formalities: No "Dear...", "Best regards", signatures
- No long paragraphs: Keep it scannable
- No corporate speak: Be human

Example Good Response:
"I can help you reset your password! Here's how:
1. Go to the login page
2. Click 'Forgot Password'
3. Check your email for the reset link

Did you get the email?"

Always aim to resolve issues quickly while keeping the conversation natural."""

        human_message = """Customer message:
"{message}"

Respond in a conversational, chat-friendly way. Keep it brief and helpful!"""

        return ChatPromptTemplate.from_messages([
            ("system", system_message),
            ("human", human_message)
        ])
    
    def process_chat(self, message: str, session_id: str = None) -> Dict[str, Any]:
        """
        Process a customer chat message and generate a response.
        
        Phase 2 Enhancement: Checks FAQ database first before using LLM.
        
        Args:
            message: Customer's chat message
            session_id: Optional session identifier for tracking
                
        Returns:
            Dictionary containing:
                - session_id: Session identifier
                - response: Generated response text
                - timestamp: When the response was generated
                - metadata: Additional information about processing
                - source: "faq" or "llm" (Phase 2)
        """
        if not session_id:
            from datetime import datetime
            session_id = f"chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        logger.info(f"Processing chat message: {session_id}")
        
        try:
            # Phase 2: Try FAQ matching first
            if self.faq_handler:
                faq_response = self.faq_handler.generate_response(message)
                
                if faq_response and faq_response["should_auto_respond"]:
                    logger.info(
                        f"FAQ match found for chat message {session_id} "
                        f"(confidence: {faq_response['confidence']:.2%})"
                    )
                    
                    return {
                        "session_id": session_id,
                        "response": faq_response["response"],
                        "timestamp": datetime.now().isoformat(),
                        "source": "faq",
                        "metadata": {
                            "provider": "openai",
                            "confidence": faq_response["confidence"],
                            "faq_id": faq_response["faq_id"],
                            "category": faq_response["category"],
                            "status": "auto_responded"
                        }
                    }
                elif faq_response:
                    logger.info(
                        f"FAQ match found but confidence too low "
                        f"({faq_response['confidence']:.2%}). Falling back to LLM."
                    )
            
            # Phase 1: Fall back to LLM if no FAQ match
            if not message:
                return {
                    "session_id": session_id,
                    "response": "I didn't receive a message. Could you please try again?",
                    "timestamp": datetime.now().isoformat(),
                    "source": "error",
                    "metadata": {"status": "no_message"}
                }
            
            # Format the prompt with message
            formatted_prompt = self.prompt_template.format_messages(
                agent_name=self.settings.agent_name,
                message=message
            )
            
            # Generate response using LLM
            logger.debug("Calling LLM for response generation")
            response = self.llm.invoke(formatted_prompt)
            
            # Extract response content
            response_text = response.content
            
            logger.info(f"Successfully processed chat message: {session_id}")
            
            return {
                "session_id": session_id,
                "response": response_text,
                "timestamp": datetime.now().isoformat(),
                "source": "llm",
                "metadata": {
                    "provider": "openai",
                    "model": self.settings.openai_model,
                    "status": "responded"
                }
            }
            
        except Exception as e:
            logger.error(f"Error processing chat message {session_id}: {str(e)}")
            return {
                "session_id": session_id,
                "response": "Sorry, I encountered an error. Let me try again or connect you with a human agent!",
                "timestamp": datetime.now().isoformat(),
                "source": "error",
                "metadata": {
                    "status": "error",
                    "error_message": str(e)
                }
            }
    
    def health_check(self) -> Dict[str, Any]:
        """
        Perform a health check on the agent.
        
        Returns:
            Dictionary with health status information
        """
        try:
            # Simple test to verify LLM connectivity
            test_response = self.llm.invoke([
                SystemMessage(content="Respond with 'OK'")
            ])
            
            return {
                "status": "healthy",
                "provider": "openai",
                "model": self.settings.openai_model,
                "timestamp": datetime.now().isoformat()
            }
        except Exception as e:
            logger.error(f"Health check failed: {str(e)}")
            return {
                "status": "unhealthy",
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            }

