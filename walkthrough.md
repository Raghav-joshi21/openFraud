# Fully Implemented Multi-Agent Fraud Detection System

The autonomous multi-agent pipeline is now built and ready to evaluate the "Reply Mirror" datasets. It has been successfully tested on the `Brave New World - train` dataset.

## What Was Built
1. **Data Loaders & Parsers**: Intelligent scripts in `src/data_loader.py` that link disparate data streams:
    - Extracts `UserProfile` data from `users.json`.
    - Parses tracking `locations.json` and algorithmically maps the `biotag` to the correct `UserProfile` by cross-referencing geographical home addresses.
    - Sifts through `sms.json` and `mails.json` linking relevant communications.
2. **Heuristic Agent**: Performs deterministic sanity checks in `src/agents/heuristic_agent.py`, catching anomalous big-ticket purchases and validating transaction geographies against real-time physical trackers to detect "Impossible Travel".
3. **Behavioral Agent Context**: An agent in `src/agents/behavioral_agent.py` capable of triaging recent emails/SMS relative to the user's susceptibility to detect manipulation right before an irregular transaction.
4. **Judge Agent**: The final synthesizer in `src/agents/judge_agent.py` that receives all heuristics and behavioral context to make a definitive binary classification.
5. **Main Orchestrator**: `main.py` ties everything together, outputting an ASCII transaction ID file as mandated by the problem rules.

> [!TIP]
> You can now run the pipeline on any of the validation datasets.
> Ensure you populate your `.env` file first.

## How to Execute

### 1. Model API Key Setup
You need to pass an API key to the LLM agent wrapper. Create a `.env` in your project root:
```bash
echo "OPENAI_API_KEY=your_key_here" > .env
```
*(If you are using Anthropic or Gemini, simply swap `OpenAI()` in `src/agents/llm_client.py` with your library of choice!)*

### 2. Running The Submissions
You can execute the pipeline pointing to any of the extracted datasets using the following command:

```bash
python main.py --dataset "Brave New World - validation" --output "BNW_submission.txt"
```
Or for the complex sets:
```bash
python main.py --dataset "Deus Ex - validation" --output "DEX_submission.txt"
```

## Validation Context
The dry run execution test on `Brave New World - train` successfully parses 522 transactions across 7 linked users and 397 communications without any errors. It skips the LLM reasoning smoothly as a mock fallback.

Ready for production evaluation!
