#!/usr/bin/env python3
"""
O3 Fraud Detection — 118k/200k on Level 2
Single API call, precision-first approach.

Usage:
    python run_o3.py --level 2
    python run_o3.py --level 2 --data-dir data/level2/eval
    python run_o3.py --level 3 --data-dir "data/level3/Deus Ex - train"

Requires:
    pip install pandas langfuse langchain-openai python-dotenv ulid-py

Environment (.env):
    OF_OPENROUTER_API_KEY=...
    LANGFUSE_PUBLIC_KEY=pk-lf-...
    LANGFUSE_SECRET_KEY=sk-lf-...
    TEAM_NAME=openfraud
"""

import argparse
import json
import os
import re
import sys

import pandas as pd
import ulid
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langfuse.langchain import CallbackHandler


def load_data(data_dir):
    """Load all available data files from the level directory."""
    data = {}

    # Transactions (required)
    tx_path = os.path.join(data_dir, "transactions.csv")
    if not os.path.exists(tx_path):
        print(f"ERROR: {tx_path} not found")
        sys.exit(1)
    data["transactions"] = pd.read_csv(tx_path)
    data["transactions"]["timestamp"] = pd.to_datetime(data["transactions"]["timestamp"])

    # Users (required)
    users_path = os.path.join(data_dir, "users.json")
    if os.path.exists(users_path):
        data["users"] = json.load(open(users_path))
    else:
        data["users"] = []

    # Optional files
    for name, filename in [
        ("sms", "sms.json"),
        ("mails", "mails.json"),
        ("locations", "locations.json"),
        ("audio", "audio"),  # directory
    ]:
        path = os.path.join(data_dir, filename)
        if name == "audio":
            if os.path.isdir(path):
                data["audio_files"] = [
                    f for f in os.listdir(path) if f.endswith((".wav", ".mp3", ".ogg"))
                ]
            else:
                data["audio_files"] = []
        elif os.path.exists(path):
            data[name] = json.load(open(path))
        else:
            data[name] = []

    return data


def map_users_to_senders(df, users):
    """Map user profiles to sender_ids via IBAN matching."""
    sid_to_user = {}
    for u in users:
        iban = u.get("iban", "")
        if not iban:
            continue
        matching = df[df["sender_iban"] == iban]["sender_id"].unique()
        if len(matching):
            sid_to_user[matching[0]] = u
    return sid_to_user


def parse_sms_by_user(sms_raw, sid_to_user):
    """Group SMS messages by user (match by first name in text)."""
    sms_by_user = {}
    for entry in sms_raw:
        text = entry.get("sms", "")
        for sid, u in sid_to_user.items():
            if u["first_name"] in text[:150]:
                sms_by_user.setdefault(sid, []).append(text.strip())
                break
    return sms_by_user


def parse_mails_by_user(mails_raw, sid_to_user):
    """Group emails by user."""
    mails_by_user = {}
    for entry in mails_raw:
        text = entry.get("mail", "")
        for sid, u in sid_to_user.items():
            if u["first_name"] in text[:300]:
                mails_by_user.setdefault(sid, []).append(text.strip()[:500])
                break
    return mails_by_user


def build_prompt(data, sid_to_user, sms_by_user, mails_by_user):
    """Build the mega-prompt with all user data."""
    df = data["transactions"]
    locations = data.get("locations", [])
    loc_df = pd.DataFrame(locations) if locations else pd.DataFrame()
    if len(loc_df) and "timestamp" in loc_df.columns:
        loc_df["timestamp"] = pd.to_datetime(loc_df["timestamp"])

    risk_kw = [
        "amaz0n", "paypa1", "netfl1x", "dhl-secure", "secure-pay",
        "verify your", "locked", "suspended", "leaked", "48 hr",
        "24 hr", "urgent action",
    ]

    parts = []
    parts.append(
        """You are a world-class fraud analyst. Analyze the following bank transaction data and identify ONLY transactions you are CERTAIN are fraudulent.

CRITICAL SCORING RULES:
- False positives (flagging legit as fraud) cost ~5-10x more than false negatives (missing fraud)
- 12 ultra-precise IDs scored 118k/200k. 154 broader IDs scored only 56k. PRECISION IS KING.
- You must flag >0 transactions (can't say "no fraud found")

HIGH-CONFIDENCE FRAUD PATTERNS:
1. Card cloning: ATM withdrawals or purchases in a city where the user's GPS definitively shows they were NOT present at that time
2. Card testing: micro-purchase (< €5) followed by large purchase at the SAME merchant on the SAME day
3. Impossible travel: two physical transactions hundreds of km apart within minutes
4. Social engineering: a transfer within hours of a phishing SMS/email that has no legitimate business explanation

DO NOT FLAG (these look suspicious but are legitimate):
- Home-city ATM withdrawals (routine cash needs, even large/frequent ones)
- Most e-commerce purchases (legitimate online shopping, even for elderly users)
- In-person payments in home city (normal daily purchases)
- Direct debits (real recurring insurance/subscription payments, even to varying IBANs)
- Transfers with salary/rent descriptions
- Transactions during confirmed travel (GPS shows user in that city)

Think step-by-step for each user. Output ONLY a JSON object:
{"fraud_ids": ["uuid1", "uuid2", ...]}

Be extremely selective. 10-20 high-confidence IDs is better than 100 uncertain ones.

DATA:
"""
    )

    for sid, u in sid_to_user.items():
        user_txs = df[df["sender_id"] == sid].sort_values("timestamp")

        parts.append(f"\n--- USER: {u['first_name']} {u['last_name']} ---")
        parts.append(
            f"Job: {u.get('job','?')}, City: {u.get('residence',{}).get('city','?')}, "
            f"Salary: {u.get('salary','?')}, Born: {u.get('birth_year','?')}"
        )
        desc = u.get("description", "")
        if desc:
            parts.append(f"Bio: {desc[:200]}")

        # Transactions
        parts.append(f"\nTransactions ({len(user_txs)}):")
        for _, r in user_txs.iterrows():
            desc_str = f"desc='{r['description']}'" if pd.notna(r["description"]) else ""
            loc_str = f"loc='{r['location']}'" if pd.notna(r["location"]) else ""
            recip = f"to={r['recipient_id']}" if pd.notna(r["recipient_id"]) else ""
            method = f"via={r['payment_method']}" if pd.notna(r["payment_method"]) else ""
            parts.append(
                f"  {r['transaction_id']} | {r['timestamp'].strftime('%Y-%m-%d %H:%M')} | "
                f"{r['transaction_type']:20s} | {r['amount']:>8.2f} | {desc_str} {loc_str} {recip} {method}"
            )

        # Phishing SMS
        user_sms = sms_by_user.get(sid, [])
        phish_sms = [
            s for s in user_sms if any(k in s.lower() for k in risk_kw)
        ]
        if phish_sms:
            parts.append(f"\nPhishing SMS ({len(phish_sms)}):")
            for s in phish_sms[:8]:
                date_m = re.search(r"Date:\s*([\d-]+)", s)
                msg_m = re.search(r"Message:\s*(.*)", s, re.DOTALL)
                if date_m and msg_m:
                    parts.append(f"  [{date_m.group(1)}] {msg_m.group(1)[:150]}")

        # Phishing emails
        user_mails = mails_by_user.get(sid, [])
        phish_mails = [
            m
            for m in user_mails
            if any(k in m.lower() for k in ["verify", "locked", "suspended", "paypa1", "amaz0n"])
        ]
        if phish_mails:
            parts.append(f"\nPhishing emails ({len(phish_mails)}):")
            for m in phish_mails[:3]:
                parts.append(f"  {m[:200]}")

        # GPS travel (away from home)
        if len(loc_df) and "biotag" in loc_df.columns:
            user_locs = loc_df[loc_df["biotag"] == sid]
            home_city = u.get("residence", {}).get("city", "")
            if len(user_locs) and home_city:
                away = user_locs[user_locs["city"] != home_city][
                    ["timestamp", "city"]
                ].drop_duplicates("city")
                if len(away):
                    parts.append(f"\nGPS travel (away from {home_city}):")
                    for _, a in away.iterrows():
                        parts.append(
                            f"  {a['timestamp'].strftime('%Y-%m-%d')}: {a['city']}"
                        )

    return "\n".join(parts)


def run_model(prompt, model_id, session_id):
    """Run a single LLM call with Langfuse tracing."""
    api_key = os.environ.get("OF_OPENROUTER_API_KEY")
    if not api_key:
        print("ERROR: OF_OPENROUTER_API_KEY not set")
        sys.exit(1)

    handler = CallbackHandler()
    llm = ChatOpenAI(
        model=model_id,
        openai_api_key=api_key,
        openai_api_base="https://openrouter.ai/api/v1",
        max_tokens=8000,
        temperature=0,
    )

    response = llm.invoke(
        prompt,
        config={
            "callbacks": [handler],
            "metadata": {"langfuse_session_id": session_id},
        },
    )

    from langfuse import Langfuse
    Langfuse().flush()

    return response.content


def extract_fraud_ids(text, valid_ids):
    """Extract and validate transaction IDs from model response."""
    # Find all UUIDs in text
    found = re.findall(
        r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", text
    )
    # Dedupe and validate
    return sorted(set(fid for fid in found if fid in valid_ids))


def main():
    parser = argparse.ArgumentParser(description="O3 Fraud Detection")
    parser.add_argument("--level", type=int, default=2, help="Challenge level (1-5)")
    parser.add_argument("--data-dir", type=str, help="Data directory (auto-detected if not set)")
    parser.add_argument("--model", type=str, default="openai/o3", help="Model ID on OpenRouter")
    parser.add_argument("--team", type=str, default=None, help="Team name (default: from TEAM_NAME env)")
    parser.add_argument("--output", type=str, default=None, help="Output file (default: predictions_levelN.txt)")
    args = parser.parse_args()

    load_dotenv(".env")

    # Auto-detect data dir
    if args.data_dir:
        data_dir = args.data_dir
    else:
        # Try common patterns
        for pattern in [
            f"data/level{args.level}",
            f"data/Level {args.level}",
        ]:
            if os.path.isdir(pattern):
                # Find subdirectory with transactions.csv
                for sub in os.listdir(pattern):
                    full = os.path.join(pattern, sub)
                    if os.path.isdir(full) and os.path.exists(os.path.join(full, "transactions.csv")):
                        data_dir = full
                        break
                else:
                    if os.path.exists(os.path.join(pattern, "transactions.csv")):
                        data_dir = pattern
                        break
                break
        else:
            print("ERROR: Could not find data directory. Use --data-dir")
            sys.exit(1)

    print(f"Data dir: {data_dir}")
    print(f"Model: {args.model}")

    # Load data
    data = load_data(data_dir)
    df = data["transactions"]
    print(f"Loaded: {len(df)} transactions, {len(data['users'])} users")

    # Map users
    sid_to_user = map_users_to_senders(df, data["users"])
    sms_by_user = parse_sms_by_user(data.get("sms", []), sid_to_user)
    mails_by_user = parse_mails_by_user(data.get("mails", []), sid_to_user)

    # Build prompt
    prompt = build_prompt(data, sid_to_user, sms_by_user, mails_by_user)
    print(f"Prompt: {len(prompt)} chars (~{len(prompt)//4} tokens)")

    # Session ID
    team = args.team or os.environ.get("TEAM_NAME", "openfraud")
    session_id = f"{team}-{ulid.new()}"

    # Run model
    print(f"\nCalling {args.model}...")
    text = run_model(prompt, args.model, session_id)
    print(f"Response: {len(text)} chars")

    # Extract IDs
    valid_ids = set(df["transaction_id"].values)
    fraud_ids = extract_fraud_ids(text, valid_ids)
    print(f"\nFraud IDs: {len(fraud_ids)}")

    # Breakdown
    fraud_df = df[df["transaction_id"].isin(fraud_ids)]
    if len(fraud_df):
        print(f"By type: {fraud_df['transaction_type'].value_counts().to_dict()}")

    # Save
    output_file = args.output or f"predictions_level{args.level}.txt"
    with open(output_file, "w") as f:
        for fid in fraud_ids:
            f.write(fid + "\n")

    print(f"\nSaved: {output_file}")
    print(f"Session ID: {session_id}")
    print(f"\nDone. Submit {output_file} with session {session_id}")


if __name__ == "__main__":
    main()
