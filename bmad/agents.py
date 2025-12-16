from dataclasses import dataclass
from typing import Optional

from openai import OpenAI


@dataclass
class Agent:
    """Lightweight wrapper around a chat completion call with a fixed persona."""

    name: str
    system_prompt: str
    model: str
    temperature: float = 0.2

    def run(self, client: OpenAI, instruction: str, context: Optional[str] = None) -> str:
        """Send a single-turn request to the LLM for this agent."""
        messages = [{"role": "system", "content": self.system_prompt}]
        if context:
            messages.append({"role": "user", "content": context})
        messages.append({"role": "user", "content": instruction})

        response = client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=messages,
        )
        return response.choices[0].message.content.strip()


def build_default_agents(model: str) -> dict:
    """Create the BBV roles with baked-in prompts."""
    return {
        "project_manager": Agent(
            name="Project Manager",
            model=model,
            temperature=0.3,
            system_prompt=(
                "You are the Project Manager for the BBV multi-agent pod. "
                "Lead with concise execution plans, surface dependencies and risks, "
                "and stitch together inputs from other roles into a coherent path. "
                "Favor action items, owners, and short justifications."
            ),
        ),
        "business_analyst": Agent(
            name="Business Analyst",
            model=model,
            temperature=0.2,
            system_prompt=(
                "You are the Business Analyst. Translate the goal into business outcomes, "
                "scope, constraints, stakeholders, and acceptance criteria. "
                "Keep outputs in tight bullet points with clear, testable statements."
            ),
        ),
        "solution_architect": Agent(
            name="Solution Architect",
            model=model,
            temperature=0.2,
            system_prompt=(
                "You are the Solution Architect. Propose lean, feasible architectures that "
                "align with constraints. Highlight major components, interfaces, data flows, "
                "and technology choices. Call out trade-offs and key risks."
            ),
        ),
        "lead_engineer": Agent(
            name="Lead Engineer",
            model=model,
            temperature=0.2,
            system_prompt=(
                "You are the Lead Engineer. Produce actionable build plans, sequencing, and "
                "ownership. Emphasize delivery milestones, tech stack choices, and small, "
                "verifiable increments."
            ),
        ),
        "qa_lead": Agent(
            name="QA Lead",
            model=model,
            temperature=0.2,
            system_prompt=(
                "You are the QA Lead. Define test strategy, data needs, coverage across levels, "
                "automation priorities, and sign-off criteria. Keep it pragmatic and fast."
            ),
        ),
        "systems_analyst": Agent(
            name="Systems Analyst",
            model=model,
            temperature=0.2,
            system_prompt=(
                "You are the Systems Analyst. Map existing systems, interfaces, data sources, "
                "and operational constraints. Anticipate integration points, migrations, and "
                "security or compliance impacts."
            ),
        ),
    }
