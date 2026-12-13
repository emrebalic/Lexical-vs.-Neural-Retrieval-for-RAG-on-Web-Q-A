# Lexical vs. Neural Retrieval for RAG on Web Q&A

BLM3120 term project by one student (the owner). A smolagents multi-agent workflow ranks
FiQA-2018 web answers with TF-IDF, BM25 and dense MiniLM retrieval and compares them in a
Streamlit GUI. Python 3.12, CPU PyTorch, Claude Haiku 4.5 through the each::labs router.

## Start here

Read these in full before you plan, build or change anything:

1. `docs/SPEC.md`: what the assignment and the proposal require, and how it is graded
2. `docs/STATUS.md`: the phases, their success criteria, and what is done
3. `README.md`: layout and setup, for a human reader

## Commands

- `.venv\Scripts\python -m pip install --no-cache-dir -r requirements.txt`: install (after CPU PyTorch, see `README.md`)
- `<TODO: tests command, once tests exist>`
- `<TODO: Streamlit command, once app/ has an entry point>`

Use `.venv\Scripts\python`, never the system Python: the system one lacks the packages.

## Required env (`.env` at the root, template in `.env.example`)

- `LLM_API_BASE`: each::labs OpenAI-compatible endpoint
- `LLM_API_KEY`: the owner's key. Never print it or write it to a log, because logs and screenshots go into the report.
- `LLM_MODEL_ID`: `anthropic/claude-haiku-4.5` (confirmed working 2026-12-13)

## Layout

- `src/config.py`: every path and setting. Import locations from here; don't hard-code paths.
- `src/tools/`: data operations as plain Python functions, used as agent tools
- `src/agents/`: main agent, six task agents, LLM-call logging
- `app/`: Streamlit GUI, three screens
- `experiments/`: performance analysis scripts; final tables and figures in `experiments/results/`
- `data/raw/`, `workspace/`, `logs/`: generated at run time and not committed, because they are large or rebuilt by the tools

## How to work

- Build only what `docs/SPEC.md` asks for. Don't build ahead.
- IMPORTANT: never send dataset contents to the LLM. Agents pass file paths in `workspace/`; only paths, counts, small samples and summary statistics may reach the model. The assignment grades this.
- IMPORTANT: every number in an agent's report comes from a tool's return value, never from the LLM. The assignment grades this too.
- Keep each task agent in its own small module and each tunable parameter in one place. The demo includes an unannounced live change (a parameter, a report field, switching an agent off) that the owner must make in minutes.
- Install with `--no-cache-dir`: the C: drive had 2.2 GB free on 2026-12-13, and the CUDA PyTorch build failed with "No space left on device".
- Find the root cause, with evidence, before you fix anything. Change one thing at a time.
- Code, comments, prompts and the report are in English. Talk to the owner in Turkish.

## Commits

- At the end of each phase, commit and push to `origin main`. The owner asked for this on 2026-12-13.
- Never commit `.env`, data, embeddings or logs, because they hold the key or are too large.
- Update `docs/STATUS.md` when you finish a phase, in the same commit.

## Not in scope

- Rerankers, hybrid retrieval, fine-tuning, or more than three algorithms: the proposal fixes the three.
- GPU support: the disk cannot hold the CUDA build.
- Sending the submission email: the owner sends it.

## Done

Stop when every success criterion in `docs/STATUS.md` is ticked and `TP_25011610.zip` is
built. The deadline is Sunday 13 Dec 2026 23:59: prefer an end-to-end working system to polish.
