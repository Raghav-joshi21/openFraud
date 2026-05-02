# Reply Mirror — Multi-Agent Fraud Detection Studio 🛡️

A hybrid AI system for fraud detection that combines rule-based heuristics, anomaly detection, behavioral NLP, audio analysis, and LLM adjudication.

## 🚀 What this repo delivers
- **End-to-end fraud detection pipeline** across transaction, location, communication, and audio signals.
- **Multi-agent collaboration** with Memory, Narrative, and Consensus components feeding a judge phase.
- **Browser UI + REST API** for dataset selection, progress tracking, and result delivery.
- **Langfuse-compatible session tracing** for challenge submissions.
- **Threshold optimization mode** to evaluate multiple detection sensitivities.

---

## 🧠 System Architecture

```mermaid
flowchart TB
    A[Dataset Loader] --> B[Feature Engineering]
    B --> C[Rule Engine]
    C --> D[ML Anomaly Detector]
    D --> E[NLP Behavioral Scoring]
    E --> F[Audio Processor]
    F --> G[Score Fusion]
    G --> H[LLM Judge / Final Decision]
    H --> I[Result Export]

    subgraph AGENTS
      M[Memory Agent]
      N[Narrative Agent]
      X[Consensus Mediator]
    end

    A --> M
    A --> N
    C --> X
    M --> C
    N --> C
    X --> C
```

### Key pipeline stages
- **Feature Engineering**: computes behavioral features like transaction z-scores, travel speed, and risk context from activity logs.
- **Rule Scoring**: applies travel, recipient novelty, burst transfer, and balance depletion heuristics.
- **ML Anomaly Detection**: learns patterns in transaction data and flags statistical outliers.
- **NLP Behavioral Scoring**: analyzes SMS and email content plus transaction descriptions for fraud signals.
- **Audio Analysis**: transcribes audio evidence and scores extortion or phishing language.
- **Score Fusion**: blends all scores into a final risk value.
- **LLM Judge**: adjudicates borderline cases and confirms suspicious transactions.

---

## 📦 Repository Layout

```text
.
├── api.py                  # FastAPI bridge and browser frontend server
├── main.py                 # CLI pipeline entrypoint
├── README.md               # Project overview and usage guide
├── requirements.txt        # Python dependencies
├── frontend/               # Browser UI assets
├── results/                # Generated fraud IDs and outputs
├── datasets/               # Training/validation datasets
└── src/
    ├── engine/             # Core pipeline modules
    │   ├── runner.py
    │   ├── features.py
    │   ├── rules.py
    │   ├── ml_detector.py
    │   └── audio.py
    └── agents/             # Multi-agent reasoning and LLM judge
```
```

## 🔧 Setup and Run

### Install dependencies

```bash
python3 -m pip install -r requirements.txt
```

### Configure environment

Create a `.env` file in the repo root:

```env
OPENROUTER_API_KEY=your_key
LANGFUSE_PUBLIC_KEY=your_key
LANGFUSE_SECRET_KEY=your_key
LANGFUSE_HOST=https://challenges.reply.com/langfuse
TEAM_NAME=openFraud
```

### Run the browser UI

```bash
python3 api.py
```

Open `http://localhost:8000` in your browser.

### Run a dataset directly

```bash
python3 main.py --dataset "Deus Ex - train" --threshold 0.55
```

### Run threshold optimization

```bash
python3 main.py --dataset "Deus Ex - train" --optimize
```

---

## 📁 Dataset format

Each dataset directory should contain:
- `transactions.csv`
- `users.json`
- `locations.json`
- `sms.json`
- `mails.json`
- `audio/` *(optional)*

Example datasets are stored under `datasets/`.

---

## ✅ Result output
- Outputs are written to `results/`
- Filenames use dataset names and threshold tags
- Each line contains one suspicious `transaction_id`

---

## 📈 Flow overview

```mermaid
flowchart LR
    subgraph INPUT
      D[transactions.csv]
      U[users.json]
      L[locations.json]
      S[sms.json]
      M[mails.json]
      A[audio/]
    end

    D --> F[Feature Engineering]
    U --> F
    L --> F
    S --> N[Behavioral Signals]
    M --> N
    F --> R[Rule Scoring]
    F --> ML[Anomaly Detection]
    N --> NF[NLP Score]
    A --> AP[Audio Score]
    R --> SF[Score Fusion]
    ML --> SF
    NF --> SF
    AP --> SF
    SF --> J[LLM Judge + Final Decision]
    J --> O[results/*.txt]
```

---

## 📝 Notes
- The system is designed to support both automated batch processing and interactive analysis.
- Langfuse tracing is only enabled when environment credentials are provided.
- Results are deduplicated and sorted for submission readiness.

---

## 🚀 Making this a new branch or repo
If you want to treat this as a fresh repository, create a new Git branch and commit the README update locally:

```bash
git checkout -b new-readme
git add README.md
git commit -m "Update README with architecture, flowcharts, and usage guide"
```
