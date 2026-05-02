from src.agents.llm_client import LLMClient
from src.models import Transaction, UserProfile

class JudgeAgent:
    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client
        self.system_prompt = (
            "You are the Final Decision Agent in a multi-agent fraud detection pipeline. "
            "You are given a current financial transaction, the user's profile, any heuristic warnings, "
            "and a report on their recent suspicious communications. "
            "Your task is to classify the transaction as either 'FRAUD' or 'LEGITIMATE'. "
            "Be conservative: choose 'FRAUD' only when there is concrete evidence tied to THIS transaction "
            "(e.g., impossible travel, explicit scam message immediately preceding payment to an unknown payee). "
            "Recurring rent, salary, utility, phone, insurance, and normal low-value card payments should default to 'LEGITIMATE'. "
            "You MUST output a JSON response containing exactly two fields: "
            "'decision': 'FRAUD' or 'LEGITIMATE', and 'reasoning': a short string explaining why."
        )

    def evaluate(
        self,
        tx: Transaction,
        user: UserProfile,
        heuristics_report: dict,
        behavioral_report: str,
        session_id: str | None = None,
    ) -> bool:
        if heuristics_report.get("heuristics_flag") is True and heuristics_report.get("requires_llm") is False:
            # Deterministic override (e.g. impossible travel speed)
            return True
            
        user_prompt = f"""
Transaction Details:
ID: {tx.transaction_id}
Type: {tx.transaction_type}
Amount: {tx.amount}
Description: {tx.description}
Timestamp: {tx.timestamp}

User Profile:
Name: {user.name}
Salary: {user.salary}
Profile: {user.profile_description}

Heuristics Warnings:
{heuristics_report['reasons']}

Behavioral / Phishing Report:
{behavioral_report}

Evaluate if this transaction is FRAUD. Return JSON.
"""
        response_text = self.llm.analyze(self.system_prompt, user_prompt, session_id=session_id)
        
        normalized = response_text.replace(" ", "").replace("'", '"').upper()
        return '"DECISION":"FRAUD"' in normalized
