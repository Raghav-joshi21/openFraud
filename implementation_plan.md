# Reply Mirror Challenge - Fraud Detection Agents Implementation Plan

## Goal Description
Build an autonomous, multi-agent AI system capable of identifying evolving fraudulent financial transactions in the "Reply Mirror" metropolis. The solution will process transactions along with rich contextual data (user profiles, communications, and geolocation) to determine if a transaction is legitimate or fraudulent. The output will be a list of flagged transaction IDs.

The architecture emphasizes economical sustainability and operational efficiency, utilizing a multi-agent workflow that only invokes heavy LLM analysis when heuristic thresholds are met, or utilizes specialized agents to gather context.

## User Review Required
> [!IMPORTANT]
> **LLM Provider & Cost:** The agent-based system relies on an LLM to analyze complex behavioral patterns (e.g., evaluating SMS/email phishing susceptibility). We will need to set up an LLM API (e.g., OpenAI, Google Gemini, Anthropic). Please confirm which provider and API Key you would prefer to use, as the system will make various calls.
> 
> **Framework Choice:** I plan to build this using pure Python with direct LLM API calls rather than a heavy framework like AutoGen/Langchain, to maximize performance, control, and transparency over the prompts. Let me know if you strongly prefer an existing framework.

## Proposed Architecture

To balance accuracy with economic impact (minimizing unnecessary LLM calls), we will implement a multi-stage, multi-agent pipeline:

1. **Context Ingestion Agent**: Pre-processes `users.json`, `mails.json`, `sms.json`, and `locations.json` to build a localized knowledge base for each user. It flags users who have recently received or interacted with suspicious communications (phishing/vishing).
2. **Heuristic Filter Agent (Deterministic)**: A fast, rule-based filter that checks for basic impossibilities (e.g., transaction location vs. physical location in `locations.json` at the time of the transaction, impossible travel velocity). This filter handles obvious fraud or clears highly regular transactions to save LLM tokens.
3. **Behavioral Analysis Agent (LLM)**: For transactions that require deeper review, this agent receives the transaction details, the user's susceptibility profile, recent communications, and past history. It uses an LLM to reason whether the transaction perfectly aligns with the user's habits or signifies an anomaly (e.g., a senior citizen suddenly sending crypto to a new vendor after a convincing SMS).
4. **Judge Agent (LLM)**: Gathers reports from the previous stages and makes the final determination (Fraud or Legitimate).

## Proposed Changes

### 1. Data Models & Setup
#### [NEW] `src/models.py`
Data classes (Pydantic or standard Dataclasses) for `Transaction`, `User`, `Location`, and `Message`.

#### [NEW] `src/data_loader.py`
Functions to load and index the datasets efficiently.
- `load_users()`: Maps user IDs to their demographic and behavior profile.
- `load_communications()`: Indexes SMS and emails per user.
- `load_locations()`: Creates spatial-temporal indexes for users' biotags.

### 2. Agent Implementations
#### [NEW] `src/agents/heuristic_agent.py`
Implements the speed/distance checks. Identifies if the user's biotag contradicts the transaction location or if the transaction is happening at highly unusual hours for their demographic without prior context.

#### [NEW] `src/agents/llm_client.py`
A robust wrapper for the LLM API calls with retries, system prompts, and structured output parsing.

#### [NEW] `src/agents/behavioral_agent.py`
Constructs prompts containing the user's text description, their recent emails/SMS (looking for phishing indicators like 'URGENT', 'Account Locked', 'Verify Identity'), and the transaction description. Asks the LLM to provide a risk score and reasoning.

#### [NEW] `src/agents/judge_agent.py`
Receives the outputs from the Heuristic Agent and Behavioral Agent. Outputs a final binary decision for the transaction.

### 3. Execution Pipeline
#### [NEW] `main.py`
The orchestrator script. It will iterate through `transactions.csv`, run the agent pipeline, and write the fraudulent transaction IDs to an output text file as mandated by the challenge rules.

#### [NEW] `requirements.txt`
Dependencies (e.g., `openai`, `pydantic`, `pandas`, `geopy` for distance calculations).

## Open Questions

> [!WARNING]
> 1. Which LLM API should we use for the AI agents? (e.g. OpenAI `gpt-4o-mini`, Anthropic `claude-3-haiku`, Google `gemini-1.5-flash`)
> 2. Because of the size of the dataset (e.g., the validation sets are quite large), we should prioritize a fast, affordable model. Do you have API keys available for testing?

## Verification Plan

### Automated Tests
- Run the pipeline on a subset of `Brave New World - train` (e.g. the first 50 transactions) to ensure the agents run correctly, handle data parsing errors, and generate consistent JSON outputs.
- Verify that the final execution produces a plain ASCII text file containing only the flagged Transaction IDs.

### Manual Verification
- Review the LLM outputs and agent reasoning logs for a known suspicious transaction (e.g., one preceded by an "Amazon Security" SMS alert) to confirm the AI correctly connects the dots.
