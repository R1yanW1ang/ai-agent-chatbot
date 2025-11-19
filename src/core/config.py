"""
Configuration management for the Customer Support AI Agent.
Handles environment variables and application settings.
"""

import os
from typing import Literal
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # OpenAI Settings
    openai_api_key: str = Field(default="", description="OpenAI API key")
    openai_model: str = Field(
        default="gpt-4o-mini",
        description="OpenAI model name"
    )
    
    # Agent Settings
    agent_name: str = Field(
        default="CustomerSupportBot",
        description="Name of the agent"
    )
    agent_temperature: float = Field(
        default=0.1,
        description="Temperature for LLM responses"
    )
    max_tokens: int = Field(
        default=1000,
        description="Maximum tokens in response"
    )
    
    # FAQ Settings (Phase 2)
    faq_confidence_threshold: float = Field(
        default=0.75,
        description="Minimum confidence (0.0-1.0) to auto-respond with FAQ"
    )
    
    # Logging
    log_level: str = Field(default="INFO", description="Logging level")
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


def get_settings() -> Settings:
    """Get application settings."""
    return Settings()


def validate_config(settings: Settings) -> bool:
    """
    Validate that required configuration is present.
    
    Args:
        settings: Settings object to validate
        
    Returns:
        bool: True if configuration is valid
        
    Raises:
        ValueError: If required configuration is missing
    """
    if not settings.openai_api_key:
        raise ValueError(
            "OPENAI_API_KEY is required. "
            "Please set it in your .env file."
        )
    
    return True

