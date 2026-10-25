import argparse
from pathlib import Path

from a_scheduler import RiscvScheduler


def read_block(path):
    """Read instructions, ignoring blank lines and # comments."""
    instructions = []

    for line in path.read_text(encoding="utf-8").splitlines():
        instruction = line.split("#", 1)[0].strip()

        if instruction:
            instructions.append(instruction)

    return instructions


def main():
    parser = argparse.ArgumentParser(
        description="Print the input block's pipeline diagram."
    )
    parser.add_argument(
        "file",
        type=Path,
        help="Path to one basic-block text file",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optionally save the diagram as a Markdown file",
    )
    args = parser.parse_args()

    try:
        block = read_block(args.file)
        scheduler = RiscvScheduler(block)
    except (OSError, ValueError, IndexError) as error:
        parser.error(str(error))

    schedule = tuple(range(len(block)))
    diagram = scheduler.pipeline_diagram(schedule)

    print(f"\nInput: {args.file.name}\n")
    print(diagram)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(diagram + "\n", encoding="utf-8")
        print(f"\nDiagram saved to {args.output}")


if __name__ == "__main__":
    main()
