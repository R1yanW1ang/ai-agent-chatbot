# Customer Support AI Agent

A production-level customer support chatbot built with Python and LangChain that handles ticket auto-responses, intelligent routing, internal tool integration, and reply drafting.

## Features (Phased Implementation)

### Phase 1: Basic Agent Structure ✅
- Core agent setup with LangChain
- Configuration management
- Basic ticket processing

### Phase 2-6: Coming Soon
- FAQ auto-response system
- Intelligent ticket routing
- Internal tools integration
- Conversation summarization
- Reply draft generation

## Setup

1. **Create Virtual Environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. **Install Dependencies**
```bash
pip install -r requirements.txt
```

3. **Configure Environment**
```bash
cp .env.example .env
# Edit .env with your API keys
```

4. **Run the Agent**
```bash
python src/main.py
```

## Project Structure

```
ai_agent/
├── src/
│   ├── core/           # Core agent logic
│   ├── handlers/       # Ticket handlers
│   ├── integrations/   # External system integrations
│   ├── utils/          # Utilities and helpers
│   └── main.py         # Entry point
├── data/               # Data files (FAQs, rules)
├── tests/              # Test suite
└── requirements.txt    # Dependencies
```

## Usage Example

```python
from src.core.agent import CustomerSupportAgent

agent = CustomerSupportAgent()
ticket = {
    "id": "T-12345",
    "customer_email": "user@example.com",
    "subject": "Cannot login to my account",
    "message": "I keep getting an error when trying to log in.",
    "priority": "medium"
}

response = agent.process_ticket(ticket)
print(response)
```

## Configuration

Edit `.env` file to configure:
- LLM provider (OpenAI or Anthropic)
- API keys
- Model settings
- Logging level

## Development

Run tests:
```bash
pytest tests/
```

Format code:
```bash
black src/
```

## License

MIT

