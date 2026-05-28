# LLM Style Observatory

An interactive Dash/Plotly dashboard for stylometric comparison of large language models.
Generates text from GPT-4o, Claude Sonnet, Gemini 2.5 Flash, or any Ollama/LM Studio-compatible local model on a user-supplied topic, then visualizes nine linguistic features to reveal stylometric tendencies across probability-driven language model outputs

---


| File | Description |
|---|---|
| `RJChang_llm_dash.py` | Main dashboard application |
| `corpus.csv` | Pre-built corpus of 683 responses across 15 topics and 4 writing conditions |
| `.env.example` | API key template |
| `requirements.txt` | Python dependencies |

---

## Setup & run

```bash
# 1. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows

# 2. Install dependencies
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# 3. (Optional) Add API keys to .env or enter them in the dashboard Settings panel
cp .env.example .env
# edit .env with your keys

# 4. Run
python RJChang_llm_dash.py
# → http://127.0.0.1:8050
```

---

## API keys

Live generation requires API keys for OpenAI, Anthropic, and/or Google. There are two ways
to provide them:

**Option A — .env file (local only, gitignored)**
Copy `.env.example` to `.env` and fill in your keys. The file is in `.gitignore`.

**Option B — Settings panel (runtime, session-only)**
Click **Settings** at the top of the dashboard. Enter keys into the password fields
and click *Save keys for this session*. Keys are stored only in browser session memory
(`dcc.Store`) and are gone when the tab closes.

If no keys are configured, the dashboard still runs in **corpus-only mode** —
all visualizations drawing from `corpus.csv` remain fully functional.

---

## Model configuration

The Settings panel also controls which models to include in each generation run:

- **GPT-4o, Claude Sonnet, Gemini 2.5 Flash** — toggle on/off via checklist
- **Custom LLM** — any OpenAI-compatible endpoint (Ollama, LM Studio, vLLM, etc.)
  - Base URL (e.g. `http://localhost:11434`)
  - Model name (e.g. `qwen3.5:4b`, `gemma3:4b`)
  - Optional API key, system prompt, temperature, max tokens

---

## Visualizations

- Corpus signature scatter (axis-selectable, hover for topic/condition details)
- Model checklist toggle — select or deselect any model from all charts
- Annotated text reader with inline diagnostic highlights
- Nine-panel small multiples (feature profiles per model)
- Sentence length box plots
- Diagnostic feature breakdown (stacked bar)
- TF-IDF top terms per model
- Top bigrams per model
- Shared vocabulary network
- Session fingerprint heatmap (z-scored, all runs)
---

## Research context

A stylometric reading instrument, not a detection tool, asking whether LLMs produce consistent, measurable stylistic signatures across model architectures and writing conditions.
