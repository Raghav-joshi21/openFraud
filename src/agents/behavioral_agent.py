from src.agents.llm_client import LLMClient
from src.models import UserProfile, Transaction, Communication
from typing import List

class BehavioralAgent:
    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client
        self.system_prompt = (
            "You are an expert fraud investigator AI. Your job is to analyze a user's recent communications "
            "(emails and SMS) to determine if they are the victim of a social engineering, phishing, or vishing attack. "
            "You are also given the user's demographic profile to understand their vulnerability. "
            "Output your findings focusing on ANY sign that the user was manipulated into initiating a transaction."
        )

    def analyze_communications(self, user: UserProfile, comms: List[Communication], session_id: str | None = None) -> str:
        if not comms:
            return "No suspicious communications found."
            
        # Get the most recent 10 communications (or just all if it's small)
        recent_comms = sorted(comms, key=lambda x: x.timestamp)[-20:]
        
        comms_text = "\n".join([f"[{c.timestamp}] {c.type.upper()}: {c.content}" for c in recent_comms])
        
        user_prompt = f"""
User Profile Details:
Name: {user.name}
Birth Year: {user.birth_year}
Job: {user.job}
Description: {user.profile_description}

Recent Communications:
{comms_text}

Task: Read the communications. Are there ANY clear phishing attacks, fake invoices, or urgent requests for money that " {user.name} " received? 
Provide a very brief summary of any attacks, or write 'CLEAN' if there are no suspicious messages indicating fraud.
"""
        return self.llm.analyze(self.system_prompt, user_prompt, session_id=session_id)
