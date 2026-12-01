# Data Analysis Agent

An AI agent that answers questions about a CSV dataset by writing and running Python in a secure cloud sandbox. Ask it a question in plain English and it loads the data, runs pandas code, makes plots, and can edit the data when you ask. It always works on a copy, so your original file is never changed.

Built with **OpenRouter** (LLM access), **E2B** (sandboxed code execution) and **Gradio** (web chat UI).

![Gradio chat UI](evidence/09_Gradio_UI.png)

## Features

- **Tool-using agent loop**: the model can call four tools: `run_python`, `read_file`, `write_file` and `edit_file`. It works through a problem step by step until it has an answer.
- **Step limit with a visible stop reason**: each user message gets at most **5 steps** (one step is one LLM call). Every answer ends with why it stopped (`completed`, `max_steps`, `api_error` or `empty_response`), plus steps, tool calls, tokens and time used. If the limit is reached, a final call with tools turned off makes the agent report what it found and what is unfinished, so it never stops without explanation.
- **Sandboxed execution**: all code runs inside an E2B sandbox, never on your machine. File access is restricted to `/home/user/data`, and paths outside it (including `../` tricks) are refused.
- **Your data stays safe**: the agent edits a working copy inside the sandbox. An untouched backup is kept, and edited data is only saved locally when you choose to download it, as a new timestamped file in `outputs/`.
- **Self-correction**: tools never crash the program. Errors come back to the model as text so it can fix its own mistakes. If the model repeats a call that has already failed in the same turn, the loop blocks it and tells the model to change its approach.
- **Token-aware**: tool output is capped at 4,000 characters (keeping the start and end, where errors appear) and `read_file` returns at most 200 lines per call.
- **Web UI**: live, expandable tool steps (failed steps are marked ❌), plots shown in the chat and in a gallery, a model and prompt-version picker, and a download button for the edited CSV.
- **Session logs**: every prompt, tool call and result is saved to `logs/session_*.jsonl`.

## How it works

```
User question
     │
     ▼
┌──────────────┐   tool call    ┌───────────────────────────┐
│  LLM (via    │ ─────────────▶ │  E2B sandbox              │
│  OpenRouter) │                │  run_python / read_file / │
│              │ ◀───────────── │  write_file / edit_file   │
└──────────────┘  result (text) └───────────────────────────┘
     │   repeats up to 5 steps per message
     ▼
Answer + stop reason  (+ plots, + optional edited CSV download)
```

## Project structure

```
├── agent.py               # Agent loop, tool schemas, terminal chat
├── app.py                 # Gradio web UI wrapped around the agent
├── tools.py               # Sandbox tools: run_python, read_file, write_file, edit_file
├── prompts.py             # System prompts v1 and v2
├── eval.py                # Runs scripted test questions and scores the agent
├── ground_truth.py        # Computes the expected answers locally (no LLM)
├── test_tools.py          # Tests every tool by hand, without an LLM
├── smoke tests/
│   ├── openrouter_smoke_test.py   # API key, reliability and tool-calling checks
│   └── e2b_smoke_test.py          # Sandbox start-up, upload, run, edit, error handling
├── data/
│   └── Student_Depression_Dataset.csv
├── outputs/               # Downloaded edited CSVs and saved plots
├── logs/                  # Session logs and evaluation results
└── evidence/              # Screenshots of the build and test runs
```

## Getting started

### Prerequisites

- Python 3.11 or later
- An [OpenRouter](https://openrouter.ai) API key with some credit (the default model, `openai/gpt-4o-mini`, is inexpensive)
- An [E2B](https://e2b.dev) API key

### Installation

```powershell
git clone https://github.com/kingshukpaul2005/Data-Analysis-Agent.git
cd Data-Analysis-Agent

python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
```

Create a `.env` file in the project root:

```
OPENROUTER_API_KEY=your_openrouter_key
E2B_API_KEY=your_e2b_key
```

`.env` is listed in `.gitignore`. Never commit your keys.

### Check your setup (optional but recommended)

```powershell
python "smoke tests\openrouter_smoke_test.py"
python "smoke tests\e2b_smoke_test.py" data\Student_Depression_Dataset.csv
python test_tools.py data\Student_Depression_Dataset.csv
```

## Usage

### Web UI

```powershell
python app.py
```

Open http://127.0.0.1:7860, optionally upload a CSV (under 20 MB; leave it empty to use the sample dataset), choose a model and prompt version, press **Start session**, and ask a question.

The server only accepts connections from your own computer, serves files only from `outputs/`, and blocks access to `.env`. Each browser tab gets its own sandbox, which shuts down when you start a new session or close the tab.

### Terminal chat

```powershell
python agent.py                                    # prompt v1, gpt-4o-mini
python agent.py --prompt v2 --model openai/gpt-4o
```

Chat commands: `/reset` clears the history, `/save` downloads the working copy, `/quit` exits.

### Example questions

- What is the sum of all the student costs without fees in Dhaka?
- Which home division has the highest average student spending?
- Plot the average CGPA by home division.
- Add an age-group column, then count the students in each group.

## Evaluation

The agent is tested against scripted questions whose answers are computed independently by `ground_truth.py` (no LLM involved). Each question is run 3 times, because LLM output varies between runs.

```powershell
python ground_truth.py data\Student_Depression_Dataset.csv
python eval.py --prompt v1 --repeat 3
python eval.py --prompt v2 --repeat 3
```

| Question | Expected answer |
|---|---|
| Sum of student costs without fees in Dhaka | 15,484,022 |
| Home division with the highest average spending | Khulna |
| Home division with the lowest CGPA | Sylhet |

### Results (`openai/gpt-4o-mini`)

| Run | Passed | Avg steps | Avg tool calls | Avg tokens | Avg time |
|---|---|---|---|---|---|
| First v1 run (eval bug) | 0/9 | 5.0 (limit hit) | 5.0 | 9,449 | 16.6 s |
| Prompt v1, bug fixed | 9/9 | 3.1 | 2.1 | 2,946 | 8.5 s |
| **Prompt v2** | **9/9** | **2.0** | **1.0** | **2,789** | **5.9 s** |

Raw results are in `logs/eval_*.csv`.

### What I learned

- **The first 0/9 was an environment bug, not a model failure.** `eval.py` reset the sandbox kernel with `%reset -f` between questions, which also deleted `sys`, a module E2B needs to display results. Every cell ending in a bare expression failed with `NameError: name 'sys' is not defined`. The clue was that the error always came from E2B's own code, never from the model's. The fix was to give each question a brand-new sandbox.
- **The bug exposed weak model behaviour.** The model resent identical failing code, guessed column names that don't exist, claimed results it hadn't produced, and told the user to run the code themselves. This led to the repeated-failure guard in the agent loop.
- **Prompt v2** adds the file path and column list, the step budget, an "always `print()`" rule, a mapping from everyday words to columns (e.g. "costs without fees" → `Cost_without_study`), a rule for ambiguous questions, an answer format, where to save plots, a confirmation step before edits, and data-ethics rules. It is just as accurate as v1 but answers in a single tool call, more consistently and faster.

## Responsible AI

- The sample dataset concerns student mental health. It is a public, anonymised dataset from Kaggle, and the v2 prompt keeps answers at group level rather than describing individuals.
- Data is sent to E2B (for code execution) and to the model provider through OpenRouter. Don't use personal or confidential data with this agent.
- The agent asks for confirmation before changing data and only ever edits a copy.

## Known limitations

- Only CSV files are supported for now.
- The backup in `original/` is protected from `write_file` and `edit_file`, but code run through `run_python` could still overwrite it.
- "Clear chat" in the UI resets the conversation but not the sandbox. Press **Start session** for a completely fresh start.

## Background

This project was built for the AI-Assisted Software Engineering (ASE) badge in the Brunel Talent Marketplace, following the DeepLearning.AI course *Building Coding Agents with Tool Execution*. It was developed with an AI assistant in staged iterations, with each stage verified before moving on: smoke tests, tool tests, the agent loop with evaluation, then the UI. Screenshots of each stage are in `evidence/`.

## Author

**Kingshuk Paul Peash**, BSc Computer Science, Brunel University London
[LinkedIn](https://linkedin.com/in/kingshukpaulpeash) · [GitHub](https://github.com/kingshukpaul2005)