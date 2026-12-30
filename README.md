# DataChef

> **Let your data tell its story.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Polars](https://img.shields.io/badge/engine-Polars-orange.svg)](https://pola.rs/)
[![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97-Hugging%20Face-yellow.svg)](https://huggingface.co/)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

[Architecture Guide](architecture.md) · [Agent Design & Bounded Loop](agents.md) · [Contributing Guidelines](CONTRIBUTING.md) · [Issue Tracker](https://github.com/ajatshatru01/DataChef/issues)

**DataChef** is an open-source AI agent for autonomous dataset investigation. It pairs open-weight language models with a local, deterministic analytical engine (powered by Polars and SciPy) to explore, audit, and investigate tabular datasets through conversational queries and autonomous discovery.

Unlike standard chatbots that hallucinate numerical facts, DataChef adheres strictly to the principle that **computation is ground truth**: the model reasons, plans, and selects analytical tools, while all calculations and statistics are computed locally on your machine.

![DataChef Dashboard](assets/demo.png)

---

## Table of Contents

- [Why DataChef?](#why-datachef)
- [Architecture & Privacy Flow](#architecture--privacy-flow)
- [Key Highlights](#key-highlights)
- [Installation from Source](#installation-from-source)
  - [Model Engine Setup](#model-engine-setup)
  - [Linux & macOS](#installation-linux-macos)
  - [Windows](#installation-windows)
  - [Alternative: Using uv](#alternative-using-uv)
- [Configuration](#configuration)
  - [In-App UI Configuration](#in-app-ui-configuration)
  - [Hugging Face Inference Providers](#hugging-face-inference-providers)
  - [Manual Configuration via .env](#manual-configuration-via-env)
- [Running the App](#running-the-app)
  - [Linux & macOS](#running-linux-macos)
  - [Windows](#running-windows)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)

---

<a id="why-datachef"></a>
## Why DataChef?

| Capability | Standard AI Chatbots | DataChef |
| :--- | :--- | :--- |
| **Data Privacy** | Raw dataset rows sent across the network | **100% Local-First** — raw data rows never leave your machine |
| **Numerical Accuracy** | Hallucinated statistical estimates | **Deterministic Ground Truth** computed locally via Polars & SciPy |
| **Visualizations** | Text explanations or static snippets | Dark-themed, interactive Plotly charts auto-generated with findings |
| **Auditability** | Ephemeral chat history | Immutable NDJSON audit trail recording every tool call, arg, and result |
| **Exploration Mode** | Requires manual, repetitive user prompting | **Autonomous Discovery** scans 7 deterministic heuristic checks |

---

<a id="architecture--privacy-flow"></a>
## Architecture & Privacy Flow

DataChef strictly separates model reasoning from data execution:

```mermaid
flowchart LR
    A[Tabular Dataset<br>CSV / Parquet] --> B[Deterministic Analytical Engine<br>Polars + SciPy]
    B ---->|"Column Schemas &<br>Summary Stats Only"| C[Open-Weight LLM<br>Ollama / Hugging Face]
    C ---->|"Structured<br>Tool Calls"| B
    B --> D[Verified Findings<br>Interactive Charts + Audit Log]
```

For complete technical specifications, consult the [Architecture Guide](architecture.md) and [Agent Design Document](agents.md).

---

<a id="key-highlights"></a>
## Key Highlights

- **Local-First Privacy Guarantee:** Raw dataset rows are **never** transmitted to the cloud. Only column schemas, summary profile statistics, and concise tool execution results cross the network boundary.
- **Computation as Ground Truth:** Numerical claims are traced to local tool output; unsupported numerical claims are flagged in the finding.
- **Autonomous Discovery Mode:** Scans datasets across 7 deterministic statistical checks without invoking AI models, generates heuristic candidate findings, and deep-dives into high-priority patterns.
- **Interactive Visualizations:** Auto-generates dark-themed Plotly charts (histograms, box plots, group bars, correlation heatmaps, trend lines).
- **Auditable & Reproducible:** Every investigation step, tool call, argument, and result is recorded into immutable NDJSON logs for verification.

<details>
<summary><b>Click to view all 11 deterministic analytical tools</b></summary>

- `get_column_stats`: Descriptive statistics (mean, median, std, min, max, quantiles).
- `compare_groups`: Group-level comparisons with Cohen's $d$ effect sizes and Kruskal–Wallis tests.
- `get_correlation`: Pairwise Pearson & Spearman correlation matrices.
- `detect_outliers`: Tukey IQR fences & Iglewicz–Hoaglin modified Z-scores.
- `analyze_trend`: Temporal monotonicity and period-over-period delta checks.
- `get_value_counts` & `run_cross_tabulation`: Categorical distributions and cross-tabs.
- `get_missing_summary`: Missing value patterns and completeness rates.
- `get_group_distribution` & `get_top_correlations`: Focused grouped and ranked summaries.
- `get_duplicate_summary`: Duplicate counts and bounded row hashes without exposing raw rows.
</details>

---

<a id="installation-from-source"></a>
## Installation from Source

DataChef is installed from source. Python 3.10–3.13 are supported across all platforms.

<a id="model-engine-setup"></a>
### Model Engine Setup (Ollama or Cloud)

To investigate datasets with AI reasoning, DataChef requires an inference engine. By default, it connects to [Ollama](https://ollama.com/) running locally:

1. **Install Ollama:**
   - **Linux:** `curl -fsSL https://ollama.com/install.sh | sh`
   - **macOS:** Download from [ollama.com](https://ollama.com/download) or install via `brew install ollama`
   - **Windows:** Download the installer from [ollama.com](https://ollama.com/download/windows)

2. **Pull the default model & ensure the server is running:**
   ```bash
   ollama pull gemma4
   ollama serve
   ```
   *(On macOS and Linux systemd, Ollama automatically runs as a background service after installation).*

> **Cloud Alternative (No local AI installation required):** If you prefer not to install Ollama locally, you can skip this step and use **Hugging Face** serverless inference instead by pasting a free API token directly in the app's **Settings** drawer.

<a id="installation-linux-macos"></a>
### Linux & macOS

**Prerequisites:** Ensure Python 3.10+ is installed (on Debian/Ubuntu: `sudo apt update && sudo apt install python3-venv python3-pip git`; on macOS: via [Homebrew](https://brew.sh/) `brew install python@3.11` or from [python.org](https://www.python.org/downloads/)).

```bash
# Clone the repository
git clone https://github.com/ajatshatru01/DataChef.git
cd DataChef

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Upgrade pip and install DataChef in editable mode with development tools
pip install --upgrade pip
pip install -e ".[dev]"
```

<a id="installation-windows"></a>
### Windows

**Prerequisites:** Install Python 3.10+ from [python.org](https://www.python.org/downloads/) (check "Add Python to PATH" during installation) or via `winget install Python.Python.3.11`.

**PowerShell:**
```powershell
# Clone the repository
git clone https://github.com/ajatshatru01/DataChef.git
Set-Location DataChef

# Create and activate virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# Upgrade pip and install DataChef in editable mode with development tools
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

**Command Prompt (cmd.exe):**
```cmd
git clone https://github.com/ajatshatru01/DataChef.git
cd DataChef
py -3.11 -m venv .venv
.\.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

> **Note on PowerShell:** If script execution is blocked on Windows, run `Set-ExecutionPolicy -Scope Process Bypass` in your terminal session or run commands directly through `.\.venv\Scripts\python.exe`.

<a id="alternative-using-uv"></a>
### Alternative: Using uv

If you have [uv](https://github.com/astral-sh/uv) installed, you can run DataChef without manual virtual environment management:

```bash
git clone https://github.com/ajatshatru01/DataChef.git
cd DataChef
uv sync --extra dev
npm ci --prefix frontend
# Start the backend, then run npm run dev --prefix frontend in a second terminal
uv run uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```

---

For programmatic access, see the [versioned API guide](docs/api.md) for uploads, sessions, job streaming and exports.

<a id="configuration"></a>
## Configuration

Once Ollama is running in the background (or a Hugging Face token is provided), DataChef requires **no configuration files to edit**:
- On first launch, DataChef automatically creates `.env` from `.env.example` pre-configured for local Ollama (`http://localhost:11434`, model `gemma4`).
- You can switch providers or update model names at any time directly in the web UI.

<a id="in-app-ui-configuration"></a>
### In-App UI Configuration

You can configure and switch model providers directly within the running application:
1. Launch DataChef and open the **Settings** drawer from the gear icon in the header bar.
2. Under **Engine & Preview**, choose your provider (**Ollama** or **Hugging Face**).
3. Enter your Hugging Face API key or customize your Ollama host and model name.
4. Click **Apply Settings** to update the session immediately without restarting.
5. *(Optional)* Toggle **Design Preview** at the bottom of the drawer to explore the React interface with sample findings when no model server is running.

<a id="hugging-face-inference-providers"></a>
### Hugging Face Inference Providers

Run inference using hosted models through Hugging Face's serverless inference infrastructure.

1. Create a Hugging Face token with **Inference Providers** permission at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
2. Enter your token directly in the application's **Settings** drawer, or set it in `.env`.

<a id="manual-configuration-via-env"></a>
### Manual Configuration via .env

<details>
<summary><b>Click to inspect manual .env file setup and options</b></summary>

If you prefer configuring via files or environment variables, `.env` is created automatically on first run, or you can copy it manually:

**Linux & macOS:**
```bash
cp .env.example .env
```

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
```

**Example `.env` settings:**

For Ollama:
```env
DATACHEF_PROVIDER=ollama
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=gemma4
```

For Hugging Face:
```env
DATACHEF_PROVIDER=huggingface
HF_API_KEY=hf_your_token_here
HF_MODEL_ID=Qwen/Qwen2.5-72B-Instruct
HF_INFERENCE_PROVIDER=auto
```
</details>

---

<a id="running-the-app"></a>
## Running the App

Activate the virtual environment and run `npm ci --prefix frontend` once from the project root. Use Node.js 22.13+ LTS or 24+.

<a id="running-linux-macos"></a>
### Linux & macOS

```bash
# Recommended: starts FastAPI (port 8000) and Vite dev server (port 5173) together
./scripts/dev.sh
```

<a id="running-windows"></a>
### Windows

Start the two servers manually in separate terminals:

```powershell
# Terminal 1: FastAPI backend wrapping the core datachef package
uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2: React + Tailwind frontend
cd frontend
npm run dev
```

Open your browser at `http://localhost:5173`.

Try **Ecommerce Orders** or **Titanic Passengers** to profile a sample and inspect candidates locally. **Run Autonomous Discovery** asks the configured model to rank candidates. **Run Selected** investigates your choices directly. Both respect `DATACHEF_MAX_DISCOVERY_CANDIDATES` (default 6).

### Frontend development and deployment

Run these commands in `frontend/` with Node.js 22.13+ LTS or 24+. After `npm ci`, the UI builds independently using the checked-in TypeScript contracts and bundled fonts.

| Command | Purpose |
| --- | --- |
| `npm run dev` | Start Vite with the local API proxy |
| `npm run lint` / `npm run typecheck` | Check React hooks and TypeScript |
| `npm test` | Run Vitest, component tests and basic axe accessibility checks |
| `npm run check` | Run lint, tests, type checking and production build |
| `npm run preview` | Preview the build locally on port 4173 |
| `npm run generate:api` | Regenerate `src/types/api.generated.ts` after backend contract changes |

For regeneration, activate the backend virtual environment first or set `PYTHON` to its interpreter. The generator reads FastAPI routes directly. It combines v1 with internal browser endpoints described in [api/frontend_schema.py](api/frontend_schema.py). The public OpenAPI document stays limited to v1. Commit the generated file with contract changes.

Vite proxies `/api` to `http://127.0.0.1:8000`. Set the shell variable `DATACHEF_PROXY_TARGET` to change the development or preview target. For a separate backend origin, set `VITE_API_ORIGIN` in `frontend/.env.local` before starting Vite or building. Use an origin without the `/api` suffix. The backend must allow the UI origin. Never put secrets in Vite variables.

To serve a production build locally, run `npm run build` and serve `frontend/dist/` at the site root. Proxy `/api/*` to one FastAPI worker with streaming response buffering disabled. Serve `index.html` for application routes such as `/audit` and `/investigate` so direct links and reloads work. Keep the server on localhost because the workspace has no authentication.

### Sessions and history

Run one backend process on localhost. Each tab has its own dataset, conversation and provider settings. Reloading the tab restores the active findings while the backend is running. Idle workspaces expire after four hours. **Stop** discards the unfinished investigation at the next processing step. An outstanding provider request may finish. Previously completed findings stay in the audit log.

The audit log and exports contain real investigations only. Preview results stay in memory. New records are stored in a browser-specific subdirectory of `DATACHEF_INVESTIGATION_DIR`. Tabs in the same browser profile and origin share this history. Clearing site storage disconnects the browser from those records, which remain on disk. Older records in the root directory remain available to local clients. This local app has no user authentication.

### Running the tests

From the project root with the development dependencies installed, run the following commands.

```bash
python -m pytest
npm test --prefix frontend
npm run build --prefix frontend
```

---

<a id="troubleshooting"></a>
## Troubleshooting

- **Ollama connection warning:** Ensure Ollama is running (`ollama serve` or system service) and that `OLLAMA_MODEL` matches the name in `ollama list`.
- **Hugging Face error:** Verify `HF_API_KEY`, model availability, and that the selected provider supports chat completions with tool calling.
- **No useful tool calls:** Use a tool-capable model; very small local models may produce conversational text instead of structured function calls.
- **Port already in use:** Stop existing processes on ports `5173` / `8000`, or run `uvicorn api.main:app --port 8001` and update the Vite proxy.
- **PowerShell script execution disabled (Windows):** Run `Set-ExecutionPolicy -Scope Process Bypass` in that terminal session.
- **Environment reset:** If configuration problems persist, delete `.env`, copy `.env.example` again, and restart the app.

---

<a id="contributing"></a>
## Contributing

Contributions are welcome! DataChef follows an **issue-first contribution workflow**:
1. Open an issue describing your proposed feature, bug fix, or improvement.
2. Confirm scope with maintainers before implementing.
3. Submit a focused pull request linked to the issue.

For full guidelines on local verification, coding standards, and architectural boundaries, see the [Contributing Guide](CONTRIBUTING.md).

---

<a id="license"></a>
## License

This project is licensed under the [MIT License](LICENSE).
