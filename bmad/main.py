import argparse

from .orchestrator import AgentResult, run_workflow


def _print_result(result: AgentResult) -> None:
    border = "-" * 72
    print(border)
    print(result.role)
    print(border)
    print(result.content.strip())
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the BBV BMAD multi-agent setup.")
    parser.add_argument(
        "--goal",
        "-g",
        required=True,
        help="Short description of what you want the BBV pod to tackle.",
    )
    parser.add_argument(
        "--model",
        "-m",
        default=None,
        help="Override the model to use (defaults to env OPENAI_MODEL or gpt-4o-mini).",
    )
    args = parser.parse_args()

    results = run_workflow(goal=args.goal, model=args.model) if args.model else run_workflow(goal=args.goal)
    for result in results:
        _print_result(result)


if __name__ == "__main__":
    main()
