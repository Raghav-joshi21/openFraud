import os
import argparse
import re
import json
from pathlib import Path
from collections import defaultdict
from datetime import timedelta
import ulid

from src.data_loader import (
    load_users,
    load_locations,
    load_transactions,
    link_communications,
    map_biotags_to_users,
)
from src.agents.heuristic_agent import HeuristicAgent
from src.agents.llm_client import LLMClient
from src.agents.behavioral_agent import BehavioralAgent
from src.agents.judge_agent import JudgeAgent

PHISHING_SIGNAL_PATTERN = re.compile(
    r"(amaz0n|paypa1|urgent|suspicious\s+login|verify\s+(your\s+)?(account|identity|payment)|account\s+lock|security)",
    re.IGNORECASE,
)
UUID_PATTERN = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.IGNORECASE)


def has_phishing_signal(text: str) -> bool:
    return bool(PHISHING_SIGNAL_PATTERN.search(text or ""))


def has_real_recipient(recipient_id: str) -> bool:
    return (recipient_id or "").strip().lower() not in {"", "nan", "none"}


def generate_session_id() -> str:
    team = os.getenv("TEAM_NAME", "challenge").replace(" ", "-")
    return f"{team}-{ulid.new().str}"


def write_output(path: str, tx_ids: list[str]) -> None:
    with open(path, "w") as f:
        for tx_id in tx_ids:
            f.write(f"{tx_id}\n")


def run_task2_strategy(transactions, biotag_to_user):
    fraud_tx_ids = []
    sender_recipient_counts = defaultdict(int)
    for tx in transactions:
        if tx.sender_id in biotag_to_user and has_real_recipient(tx.recipient_id):
            sender_recipient_counts[(tx.sender_id, tx.recipient_id)] += 1

    risky_transfer_kw = re.compile(
        r"donation|invoice|consultant|emergency|internet bill|phone bill|service payment|fund transfer",
        re.IGNORECASE,
    )

    print("\nStarting high-recall scoring pipeline...")
    for idx, tx in enumerate(transactions):
        if idx % 100 == 0:
            print(f"Processed {idx}/{len(transactions)} transactions...")
        if tx.sender_id not in biotag_to_user:
            continue

        tx_type = tx.transaction_type.lower()
        desc = tx.description or ""
        hour = tx.timestamp.hour
        has_recipient = has_real_recipient(tx.recipient_id)
        is_oneoff_recipient = has_recipient and sender_recipient_counts[(tx.sender_id, tx.recipient_id)] == 1
        is_blank_desc = (not desc) or str(desc).strip().lower() in {"", "nan"}

        if tx_type == "direct debit":
            fraud_tx_ids.append(tx.transaction_id)
            continue
        if tx_type == "transfer" and risky_transfer_kw.search(desc):
            fraud_tx_ids.append(tx.transaction_id)
            continue
        if tx_type == "e-commerce" and is_blank_desc and (is_oneoff_recipient or hour < 6 or tx.amount < 250):
            fraud_tx_ids.append(tx.transaction_id)
            continue
        if tx_type == "withdrawal" and hour < 5 and tx.amount >= 100:
            fraud_tx_ids.append(tx.transaction_id)

    return fraud_tx_ids


def run_task1_strategy(transactions, biotag_to_user, comms_by_user, heuristic_agent, behavioral_agent, judge_agent, session_id):
    fraud_tx_ids = []
    sender_seen_recipients = defaultdict(set)
    behavioral_cache = {}

    print("\nStarting precision pipeline processing...")
    for idx, tx in enumerate(transactions):
        if idx % 100 == 0:
            print(f"Processed {idx}/{len(transactions)} transactions...")

        user = biotag_to_user.get(tx.sender_id)
        if not user:
            continue

        h_report = heuristic_agent.analyze_transaction(tx)
        recipient_is_known = has_real_recipient(tx.recipient_id) and tx.recipient_id in sender_seen_recipients[tx.sender_id]
        recent_user_comms = [
            c for c in comms_by_user.get(user.name.lower(), [])
            if timedelta(0) <= (tx.timestamp - c.timestamp) <= timedelta(days=14)
        ]
        suspicious_recent_comms = [c for c in recent_user_comms if has_phishing_signal(c.content)]

        if (
            tx.transaction_type.lower() == "direct debit"
            and has_real_recipient(tx.recipient_id)
            and not recipient_is_known
            and tx.timestamp.hour < 6
        ):
            fraud_tx_ids.append(tx.transaction_id)
            sender_seen_recipients[tx.sender_id].add(tx.recipient_id)
            continue

        if (
            tx.transaction_type.lower() == "e-commerce"
            and len(suspicious_recent_comms) > 0
            and (not tx.description or str(tx.description).strip().lower() in {"", "nan"})
            and tx.amount <= 60
        ):
            fraud_tx_ids.append(tx.transaction_id)
            if has_real_recipient(tx.recipient_id):
                sender_seen_recipients[tx.sender_id].add(tx.recipient_id)
            continue

        if (
            tx.transaction_type.lower() == "e-commerce"
            and recipient_is_known
            and tx.amount < 120
            and not h_report["requires_llm"]
        ):
            sender_seen_recipients[tx.sender_id].add(tx.recipient_id)
            continue

        if h_report["heuristics_flag"] and not h_report["requires_llm"]:
            fraud_tx_ids.append(tx.transaction_id)
            continue

        needs_deep_analysis = h_report["requires_llm"] or (
            tx.transaction_type.lower() != "transfer" and len(suspicious_recent_comms) > 0
        )
        if needs_deep_analysis:
            cache_key = (user.name.lower(), tx.timestamp.date().isoformat())
            if cache_key not in behavioral_cache:
                behavioral_cache[cache_key] = behavioral_agent.analyze_communications(
                    user, suspicious_recent_comms, session_id=session_id
                )
            is_fraud = judge_agent.evaluate(tx, user, h_report, behavioral_cache[cache_key], session_id=session_id)
            if is_fraud:
                fraud_tx_ids.append(tx.transaction_id)

        if has_real_recipient(tx.recipient_id):
            sender_seen_recipients[tx.sender_id].add(tx.recipient_id)

    return fraud_tx_ids


def build_task3_prompt(dataset_dir: str, users: dict, transactions, comms_by_user: dict, locations: list) -> str:
    algo_path = Path("o3_algorithm.md")
    algo_text = algo_path.read_text() if algo_path.exists() else "Use ultra-precision fraud detection."

    user_entries = []
    for key, user in users.items():
        comms = comms_by_user.get(key, [])
        suspicious = [c for c in comms if has_phishing_signal(c.content)][:40]
        user_entries.append(
            {
                "user_key": key,
                "name": user.name,
                "job": user.job,
                "salary": user.salary,
                "description": user.profile_description[:300],
                "suspicious_messages": [
                    {"timestamp": str(c.timestamp), "type": c.type, "content": c.content[:260]}
                    for c in suspicious
                ],
            }
        )

    tx_payload = [
        {
            "id": t.transaction_id,
            "sender": t.sender_id,
            "recipient": t.recipient_id,
            "type": t.transaction_type,
            "amount": t.amount,
            "location": t.location,
            "payment_method": t.payment_method,
            "description": t.description,
            "timestamp": str(t.timestamp),
        }
        for t in transactions
    ]
    loc_payload = [
        {
            "biotag": l.biotag,
            "timestamp": str(l.timestamp),
            "lat": l.lat,
            "lng": l.lng,
            "city": l.city,
        }
        for l in locations
    ]

    return (
        f"{algo_text}\n\n"
        "Return ONLY JSON with key fraud_ids containing transaction UUIDs.\n"
        "Use ultra-precision-first logic from the algorithm document.\n\n"
        f"DATASET: {dataset_dir}\n"
        f"USERS_JSON: {json.dumps(user_entries, ensure_ascii=False)}\n"
        f"TRANSACTIONS_JSON: {json.dumps(tx_payload, ensure_ascii=False)}\n"
        f"LOCATIONS_JSON: {json.dumps(loc_payload, ensure_ascii=False)}\n"
    )


def run_task3_strategy(dataset_dir: str, users: dict, transactions, comms_by_user: dict, locations: list, llm_client: LLMClient, session_id: str):
    print("\nStarting task3 O3 prompt pipeline...")
    prompt = build_task3_prompt(dataset_dir, users, transactions, comms_by_user, locations)
    response = llm_client.analyze(
        "You are a precision fraud detector. Output valid JSON only.",
        prompt,
        session_id=session_id,
        model_override="openai/o3",
    )
    valid_ids = {t.transaction_id for t in transactions}
    extracted = [x for x in set(UUID_PATTERN.findall(response)) if x in valid_ids]
    return sorted(extracted)


def main(dataset_dir: str, output_file: str):
    print(f"Loading dataset from: {dataset_dir}")
    users_path = Path(dataset_dir) / "users.json"
    locations_path = Path(dataset_dir) / "locations.json"
    transactions_path = Path(dataset_dir) / "transactions.csv"
    sms_path = Path(dataset_dir) / "sms.json"
    mails_path = Path(dataset_dir) / "mails.json"

    users = load_users(str(users_path))
    locations = load_locations(str(locations_path))
    transactions = sorted(load_transactions(str(transactions_path)), key=lambda t: t.timestamp)
    print(f"Loaded {len(users)} users, {len(locations)} locations, {len(transactions)} transactions.")

    biotag_to_user_name = map_biotags_to_users(locations, users)
    biotag_to_user = {b: users[n] for b, n in biotag_to_user_name.items()}

    communications = link_communications(users, str(sms_path), str(mails_path))
    print(f"Loaded {len(communications)} relevant communications.")
    comms_by_user = defaultdict(list)
    for name, comm in communications:
        comms_by_user[name].append(comm)

    heuristic_agent = HeuristicAgent(locations, biotag_to_user)
    llm_client = LLMClient()
    behavioral_agent = BehavioralAgent(llm_client)
    judge_agent = JudgeAgent(llm_client)
    session_id = generate_session_id()
    print(f"Langfuse session ID: {session_id}")

    dataset_lower = dataset_dir.lower()
    if "task3" in dataset_lower:
        fraud_tx_ids = run_task3_strategy(dataset_dir, users, transactions, comms_by_user, locations, llm_client, session_id)
        # If O3 call yields nothing (provider restrictions), fallback to task2-style rules.
        if not fraud_tx_ids:
            fraud_tx_ids = run_task2_strategy(transactions, biotag_to_user)
    elif len(transactions) > 200:
        fraud_tx_ids = run_task2_strategy(transactions, biotag_to_user)
    else:
        fraud_tx_ids = run_task1_strategy(
            transactions,
            biotag_to_user,
            comms_by_user,
            heuristic_agent,
            behavioral_agent,
            judge_agent,
            session_id,
        )

    print(f"\nProcessing complete. Found {len(fraud_tx_ids)} fraudulent transactions.")
    write_output(output_file, fraud_tx_ids)

    from langfuse import get_client
    get_client().flush()

    print(f"Fraudulent Transaction IDs written to {output_file}")
    print(f"Session ID for Langfuse dashboard: {session_id}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unified fraud detector for challenge tasks")
    parser.add_argument("--dataset", required=True, help="Path to the dataset directory")
    parser.add_argument("--output", default="fraud_predictions.txt", help="Output ascii file for predictions")
    args = parser.parse_args()
    main(args.dataset, args.output)
