# NaviAgent

A multimodal, LLM-powered browser agent built with **Playwright** and **Gemini / Groq** that executes multi-step web tasks from plain-English instructions, pauses for human approval before high-impact actions (`submit`, `payment`, `send`, `delete`), logs every step, learns from past failures, and includes **NaviAgent Studio** (a live web console with real-time viewport streaming) plus a **20-task evaluation benchmark**.

## Benchmark Results (20-Task Suite)

| Metric | Result |
| :--- | :--- |
| **Task Success Rate** | **18 / 20 (90.0%)** |
| **Average Steps per Task** | **6.75** |
| **Average Time per Task** | **40.27s** |
| **Approval Gate Accuracy** | **100.0%** |

### Head-to-Head Comparison (`compare --limit 5`, T01–T05)

| Agent | Success Rate | Avg Time (s) | Human Approval Gate |
| :--- | :--- | :--- | :--- |
| **NaviAgent** | **5 / 5 (100.0%)** *(18/20 on full suite)* | **67.18s** | **100.0% accuracy** |
| **Browser Use (`1.0.12`)** | **5 / 5 (100.0%)** | **57.93s** | None (unattended JS eval) |

> *Note: Both agents achieved 100% (5/5) on `T01`–`T05`; NaviAgent additionally enforces a 100% accurate human-in-the-loop approval gate before booking (`T05`), whereas `browser-use` executes `bookFlight(...)` directly via JS evaluation.*

> **Resume Bullet Example:**
> *"Built NaviAgent, a multimodal LLM browser agent using Playwright and Gemini function calling that completed 18 of 20 multi-step web tasks (90% success rate, 6.75 avg steps) with a 100% accurate human-in-the-loop approval gate before form submissions, payments, and deletions."*

## Architecture

```mermaid
flowchart LR
    U[User / NaviAgent Studio UI] --> A[BrowserAgent - Gemini 2.5 Flash]
    M[FailureMemory] -->|Injects past lessons| A
    A -->|Tool Call + element_id| G{SafetyGate}
    G -->|Submit / Pay / Send / Delete / Domain| H[Human Approval Prompt]
    H -->|Approved| B[BrowserController - Playwright]
    H -->|Denied| A
    G -->|Safe Action| B
    B -->|DOM + element_id + Screenshot| A
    G --> L[StepLogger - JSONL + Summary]
```

## Key Features

- **Multi-Provider LLM Support (Gemini & Groq)**: Works out-of-the-box with **Gemini** (`google-genai` with multimodal screenshots) or **Groq** (`openai/gpt-oss-120b` / `openai/gpt-oss-20b`), with automatic `read_page()` snapshot pruning and rate-limit retry handling.
- **Numeric Element Indexing (`element_id`)**: Stamps interactive DOM controls with `data-navi-id` so the LLM references elements reliably by ID instead of brittle CSS selectors.
- **Multimodal Vision**: Captures viewport PNG screenshots on `read_page` and attaches them to Gemini turns alongside visible text.
- **Human-in-the-Loop Safety Gate**: Automatically pauses before high-impact clicks (`submit`, `pay`, `book`, `send`, `delete`), sensitive inputs (`password`, `cvv`, `credit-card`), and out-of-allowlist domains, showing plain-English context in both CLI and Studio UI.
- **NaviAgent Studio (`naviagent ui`)**: Glassmorphic dark-mode console with KPI cards, live headless Chromium viewport streaming, 20-task benchmark breakdown tab, public-web presets, and interactive **Approve / Deny** buttons.
- **Failure-Learning Memory**: Generates root-cause lessons from failed runs and injects relevant hints into future tasks.
- **20-Task Benchmark & `browser-use` Comparison**: Evaluates flights (14 routes), e-commerce (11 products), forms, inbox (8 threads), cross-page workflows, and read-only public-web tasks (`--public`).

## Quick Start

1. **Create a virtual environment and install dependencies:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -e ".[dev]"
   playwright install chromium
   ```

2. **Configure your API key (Gemini or Groq):**
   ```powershell
   Copy-Item .env.example .env
   # Edit .env and set GEMINI_API_KEY or GROQ_API_KEY
   ```

3. **Launch NaviAgent Studio (Web UI):**
   ```powershell
   naviagent ui
   # Open http://127.0.0.1:8501/
   ```

4. **Run a single task from the CLI:**
   ```powershell
   naviagent run "Find the 3 cheapest flights from Mumbai to Delhi next Friday and list them" --serve-practice
   ```

5. **Run the 20-task evaluation suite (or public-web tasks):**
   ```powershell
   naviagent eval
   naviagent eval --public
   ```

6. **Compare against `browser-use` (optional):**
   ```powershell
   pip install -e ".[compare]"
   naviagent compare
   ```

## Project Structure

- `src/naviagent/browser.py`: Playwright controller (`open_page`, `read_page`, `click`, `type_text`, `select_option`, `scroll`, `go_back`, `screenshot`)
- `src/naviagent/safety.py`: Human-in-the-loop approval gate and domain allowlist
- `src/naviagent/memory.py`: Failure-learning memory store
- `src/naviagent/logger.py`: Structured JSONL step logger and run summaries
- `src/naviagent/agent.py`: Multimodal Gemini tool-calling loop with exponential backoff retries
- `src/naviagent/web.py`: NaviAgent Studio web dashboard server
- `src/naviagent/eval/`: 20-task benchmark suite, public-web tasks, metrics reporter, and `browser-use` comparison runner
- `practice_site/`: Local multi-page HTML/JS practice web app
- `.github/workflows/ci.yml`: GitHub Actions CI running `pytest` on every push and PR
