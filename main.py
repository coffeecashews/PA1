import argparse
from pathlib import Path

from dotenv import load_dotenv

from graph import collect_tool_outputs, run_analysis


def main() -> None:
    """Parse CLI arguments and run the battery trading analysis workflow.

    Args:
        None. Command-line arguments are read from sys.argv.

    Returns:
        None. The generated report or evidence JSON is printed to stdout.

    Description:
        The CLI exposes the dataset path and output path explicitly. The default data
        path points at the bundled sample CSV so reviewers can run the project
        immediately, while `--data` allows any compatible dataset.
    """
    load_dotenv()
    parser = argparse.ArgumentParser(description="Battery trading analysis agent")
    parser.add_argument(
        "--data",
        type=str,
        default="data/data.csv",
        help="Path to input CSV dataset",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="sample_output.md",
        help="Path to save the generated report",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional model override, e.g. openai/gpt-4o-mini",
    )
    parser.add_argument(
        "--evidence",
        action="store_true",
        help="Print deterministic tool outputs without calling the report LLM",
    )
    args = parser.parse_args()

    if args.evidence:
        evidence = collect_tool_outputs(args.data)
        print("\n=== Deterministic Tool Outputs ===\n")
        import json

        print(json.dumps(evidence, indent=2))
        return

    report = run_analysis(args.data, model=args.model, verbose=True)

    print("\n=== Battery Trading Analysis Report ===\n")
    print(report)

    output_path = Path(args.output)
    output_path.write_text(report, encoding="utf-8")
    print(f"\nSaved report to {output_path.resolve()}")


if __name__ == "__main__":
    main()
