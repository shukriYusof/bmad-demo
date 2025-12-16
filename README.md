# BBV BMAD setup

Lightweight, single-command multi-agent kickoff for BBV with the following roles:

- Project Manager
- Business Analyst
- Solution Architect
- Lead Engineer
- QA Lead
- Systems Analyst

Each agent has a dedicated prompt and the Project Manager stitches everything into a final plan.

## Prerequisites

- Python 3.9+
- An OpenAI API key (`OPENAI_API_KEY`)

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env  # add your OPENAI_API_KEY, optionally OPENAI_MODEL
```

## Run

Pass in the goal you want the BBV pod to tackle:

```bash
python -m bmad --goal "Deliver a BBV web portal for customer onboarding in Q1"
```

You can override the model with `--model` or by setting `OPENAI_MODEL` (defaults to `gpt-4o-mini`).

Outputs are printed in order: PM kickoff, BA, Systems Analyst, Solution Architect, Lead Engineer, QA Lead, and PM synthesis.

## Customizing

- Edit `bmad/agents.py` to tweak role prompts or add new ones.
- Adjust orchestration steps in `bmad/orchestrator.py` if you want a different flow or extra iterations.
