import os
from langfuse.openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

class LLMClient:
    def __init__(self, model="openai/gpt-4o-mini"):
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            print("WARNING: OPENROUTER_API_KEY not found. LLM calls will fail or use mock data.")
            
        # Using the Langfuse drop-in replacement
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        ) if api_key else None
        
        self.model = model
        
    def analyze(
        self,
        system_prompt: str,
        user_prompt: str,
        session_id: str | None = None,
        model_override: str | None = None,
    ) -> str:
        if not self.client:
            return "MOCK_RESPONSE: Fraud detected due to missing API Key"
            
        try:
            request_kwargs = {
                "model": model_override or self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.1,
                "name": "fraud_detection_chain",
            }
            if session_id:
                request_kwargs["metadata"] = {"langfuse_session_id": session_id}

            response = self.client.chat.completions.create(
                **request_kwargs
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"LLM API Error: {e}")
            return f"ERROR: {str(e)}"
