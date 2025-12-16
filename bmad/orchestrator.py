import os
from dataclasses import dataclass
from typing import Dict, List, Optional

from dotenv import load_dotenv
from openai import OpenAI

from .agents import Agent, build_default_agents


@dataclass
class AgentResult:
    role: str
    content: str


def _require_api_key() -> None:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key or key.lower() == "your_openai_key_here":
        raise RuntimeError(
            "OPENAI_API_KEY is missing or still set to the placeholder. "
            "Add your real key in .env (see .env.example) or export it in your shell."
        )


def run_workflow(goal: str, model: Optional[str] = None) -> List[AgentResult]:
    """Run a single-pass workflow across all BBV roles."""
    load_dotenv()
    _require_api_key()

    selected_model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    client = OpenAI()
    agents: Dict[str, Agent] = build_default_agents(selected_model)

    pm = agents["project_manager"]
    ba = agents["business_analyst"]
    sys_analyst = agents["systems_analyst"]
    sa = agents["solution_architect"]
    lead_eng = agents["lead_engineer"]
    qa = agents["qa_lead"]

    results: List[AgentResult] = []

    kickoff = pm.run(
        client=client,
        context=f"Goal: {goal}",
        instruction=(
            "Kick off the work. List top 3 priorities, top 3 risks, and the immediate next checks "
            "you need from BA, Systems Analyst, Architect, Engineering, QA. Keep it under 120 words."
        ),
    )
    results.append(AgentResult(role=pm.name, content=kickoff))

    ba_notes = ba.run(
        client=client,
        context=f"Goal: {goal}\nPM kickoff: {kickoff}",
        instruction=(
            "Produce business-facing bullets: objectives, success metrics, in-scope vs out-of-scope, "
            "constraints (budget/timeline/compliance), stakeholders, user personas, acceptance criteria, "
            "and open questions. Max 12 bullets."
        ),
    )
    results.append(AgentResult(role=ba.name, content=ba_notes))

    sys_notes = sys_analyst.run(
        client=client,
        context=f"Goal: {goal}\nBA notes:\n{ba_notes}",
        instruction=(
            "Map current state and integration impacts. Identify existing systems/data sources to touch, "
            "interfaces, auth/security concerns, migration or cutover issues, and operational constraints. "
            "Provide concise bullet points (<=10)."
        ),
    )
    results.append(AgentResult(role=sys_analyst.name, content=sys_notes))

    architecture = sa.run(
        client=client,
        context=f"Goal: {goal}\nBA notes:\n{ba_notes}\nSystems Analyst:\n{sys_notes}",
        instruction=(
            "Propose a lean architecture: key components, data flows, integrations, and technology choices. "
            "Call out risks/assumptions and how to validate them quickly. Keep under 150 words."
        ),
    )
    results.append(AgentResult(role=sa.name, content=architecture))

    build_plan = lead_eng.run(
        client=client,
        context=(
            f"Goal: {goal}\nArchitecture:\n{architecture}\nSystems Analyst:\n{sys_notes}\nBA:\n{ba_notes}"
        ),
        instruction=(
            "Create an engineering plan: phases with deliverables, owners (by role), sequencing, and "
            "decision points. Include a short tech stack summary and any quick spikes. Limit to 12 bullets."
        ),
    )
    results.append(AgentResult(role=lead_eng.name, content=build_plan))

    qa_plan = qa.run(
        client=client,
        context=(
            f"Goal: {goal}\nArchitecture:\n{architecture}\nEngineering plan:\n{build_plan}\nBA:\n{ba_notes}"
        ),
        instruction=(
            "Define QA strategy: critical risks to cover first, test levels, data needs, environments, "
            "automation priorities, and exit criteria. Prefer concise bullets (<=10)."
        ),
    )
    results.append(AgentResult(role=qa.name, content=qa_plan))

    final = pm.run(
        client=client,
        context=(
            f"Goal: {goal}\nBA:\n{ba_notes}\nSystems Analyst:\n{sys_notes}\nArchitecture:\n{architecture}\n"
            f"Engineering:\n{build_plan}\nQA:\n{qa_plan}"
        ),
        instruction=(
            "Synthesize a single, concise plan for leadership: objectives, proposed solution shape, "
            "deliverables/milestones, owners, key risks with mitigations, and immediate next steps. "
            "Stay within 180 words."
        ),
    )
    results.append(AgentResult(role=f"{pm.name} (synthesis)", content=final))

    return results
