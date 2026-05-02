# O3 Fraud Detection Algorithm — 118k/200k on Level 2

## Score: 118,000 / 200,000 pts

## Key Insight
**Precision >>> Recall.** FP penalty is ~5-10x FN penalty. Flagging 12 ultra-certain IDs = 118k. Flagging 154 IDs = only 56k.

## Architecture
Single API call to `openai/o3` via OpenRouter. No multi-step pipeline needed.

## Prompt Strategy

### System Context
You feed the model ALL data for ALL users in one prompt (~19k tokens):
- User profiles (name, job, city, salary, age, description)
- ALL transactions per user (id, timestamp, type, amount, description, location, recipient, payment_method)
- Phishing SMS received (extracted: date + message text for suspicious ones)
- GPS travel data (away-city visits with dates)

### Critical Instructions in Prompt
```
CRITICAL SCORING CONTEXT:
- False positives are EXTREMELY costly — much more than missing actual fraud
- Best score: 118k with ONLY 12 IDs
- Flagging ALL e-commerce + ALL withdrawals (154 IDs) scored only 56k

YOUR APPROACH:
1. Only flag transactions with OVERWHELMING evidence
2. Card cloning: withdrawals in a city where user's GPS shows they were NOT present
3. Card testing: micro-purchase + large purchase at same merchant, same day
4. Social engineering: transfer within hours of phishing AND no legit business explanation

DO NOT FLAG:
- Home-city withdrawals (routine ATM usage)
- E-commerce purchases (mostly legit online shopping)
- In-person payments (almost all legit)
- Direct debits (real recurring payments)
- Transfers with plausible descriptions
- Anything <90% confidence
```

### Output Format
```json
{"fraud_ids": ["uuid1", "uuid2", ...]}
```

## What O3 Found (12 IDs)

### Pattern 1: Card Cloning Ring (10 ATM withdrawals)
Cards cloned across users — used at ATMs in OTHER users' cities:

| Victim | Card Used In | # Withdrawals |
|--------|-------------|---------------|
| Pauline (Feltham, UK) | Piossasco, Italy (Silvestro's city) | 2 |
| Tania (Pfarrkirchen, DE) | Piossasco, Italy (Silvestro's city) | 2 |
| Silvestro (Piossasco, IT) | Bremen, Germany (Vitus's city) | 3 |
| Vitus (Bremen, DE) | Gautier, USA (Jim's city) | 3 |

Key signal: GPS confirms victim was in their HOME city at the time of the ATM withdrawal.

### Pattern 2: Card Testing (2 e-commerce)
Gerhild Caspar — same merchant (PAYCL92396 / ClickCove Market), same day:
- 2087-09-02 08:05 → €1.85 (test if card works)
- 2087-09-02 08:39 → €934.73 (real fraudulent purchase)

## What DOESN'T Work (tried and scored worse)
- [x] ALL e-commerce + ALL withdrawals (154 IDs) = 56k
- [x] Adding direct debits = score drops to 25-36k
- [x] Adding "job mismatch" transfers (retired → "consultant fee") = drops score
- [x] Adding phishing-triggered transfers = drops score
- [x] Adding in-person payments = drops to 41k
- [x] LLM-based analysis (Claude Sonnet, GPT-4o) flagging 150+ IDs = 22-33k

## How to Adapt for Other Levels

### Level 1 (simpler)
Same approach but patterns may be different. Feed all data, ask for ultra-precise fraud only.

### Level 3 (Deus Ex — has audio)
- Transcribe audio files first (use Gemini Flash via OpenRouter, ~$0.00014/file)
- Add transcripts to user data in prompt
- Same precision-first strategy
- Audio may contain: social engineering calls, scam instructions, coerced transfers

### General Tips
1. **ONE API call** — efficiency score matters (Langfuse tracks calls/latency)
2. **Temperature=0** — deterministic output
3. **max_tokens=8000** — enough for JSON response
4. **Use O3** — best cost/quality ratio for this task ($0.08/call)
5. **Validate output** — check UUIDs exist in actual transaction data
6. **New session ID every submission** — format: `{TEAM_NAME}-{ULID}`

## Code Skeleton

```python
import os, json, re, ulid
from dotenv import load_dotenv
from langfuse.langchain import CallbackHandler
from langchain_openai import ChatOpenAI

load_dotenv('.env')

# 1. Load ALL data
transactions = pd.read_csv("data/.../transactions.csv")
users = json.load(open("data/.../users.json"))
sms = json.load(open("data/.../sms.json"))       # if exists
mails = json.load(open("data/.../mails.json"))    # if exists
locations = json.load(open("data/.../locations.json"))  # if exists

# 2. Build mega-prompt with ALL data per user
prompt = build_prompt(transactions, users, sms, mails, locations)
# Include: user profiles, ALL transactions, phishing messages, GPS travel

# 3. Single O3 call with Langfuse tracing
sid = f"teamname-{ulid.new()}"
handler = CallbackHandler()
llm = ChatOpenAI(
    model="openai/o3",
    openai_api_key=os.environ["OPENROUTER_API_KEY"],
    openai_api_base="https://openrouter.ai/api/v1",
    max_tokens=8000,
    temperature=0
)
response = llm.invoke(prompt, config={
    "callbacks": [handler],
    "metadata": {"langfuse_session_id": sid}
})
from langfuse import Langfuse; Langfuse().flush()

# 4. Parse + validate
text = response.content
fraud_ids = re.findall(r'[0-9a-f]{8}-[0-9a-f]{4}-...-[0-9a-f]{12}', text)
valid = set(transactions['transaction_id'])
fraud_ids = [fid for fid in set(fraud_ids) if fid in valid]

# 5. Save
with open("predictions.txt", "w") as f:
    for fid in sorted(fraud_ids):
        f.write(fid + "\n")
print(f"Session: {sid}, IDs: {len(fraud_ids)}")
```

## Langfuse Setup
```
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com  # or challenge-specific host
```

## Budget
O3 costs ~$0.08 per call with this prompt size. You can run 500 calls for $40.
