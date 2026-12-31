# NaviAgent

An LLM-powered browser agent built with **Playwright** and **Gemini (`google-genai`)** that completes multi-step web tasks from plain-English instructions, pauses for human approval before high-impact actions (`submit`, `payment`, `send`, `delete`), logs every step, learns from past failures, and benchmarks against a 20-task suite (with optional `browser-use` comparison).

## Quick Start

1. **Create a virtual environment and install dependencies:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -e ".[dev]"
   playwright install chromium
   ```

2. **Configure your Gemini API key:**
   ```powershell
   Copy-Item .env.example .env
   # Edit .env and set GEMINI_API_KEY
   ```

3. **Run a single task:**
   ```powershell
   naviagent run "Find the 3 cheapest flights to Delhi next Friday and list them" --serve-practice
   ```

4. **Run the 20-task evaluation suite:**
   ```powershell
   naviagent eval --serve-practice
   ```

5. **Compare against `browser-use` (optional):**
   ```powershell
   pip install -e ".[compare]"
   naviagent compare --serve-practice
   ```

## Project Structure

- `src/naviagent/browser.py`: Playwright browser controller (`open_page`, `click`, `type_text`, `read_page`, `screenshot`, `scroll`, `go_back`)
- `src/naviagent/safety.py`: Human-in-the-loop approval gate for submit, payment, send, and delete actions
- `src/naviagent/memory.py`: Failure-learning memory store that records lessons from failed runs
- `src/naviagent/logger.py`: Structured JSONL step logger and run metrics
- `src/naviagent/agent.py`: Gemini function-calling agent loop
- `src/naviagent/eval/`: 20-task benchmark suite, metrics reporter, and `browser-use` comparison runner
- `practice_site/`: Local multi-page HTML/JS practice web app for safe, deterministic testing
