"""Export the pinned BigCodeBench Instruct full split to this artifact's task format.

Run after installing requirements-benchmarks.txt. The reviewer/evaluator code checks
the exported dataset hash before using it.
"""

import argparse
import json
from pathlib import Path

from bigcodebench.data import get_bigcodebench, get_bigcodebench_hash


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="external/bcb_work/bcb_full.json")
    args = parser.parse_args()

    dataset = get_bigcodebench(subset="full")
    payload = {
        "hash": get_bigcodebench_hash(subset="full"),
        "tasks": {
            task_id: {
                key: task[key]
                for key in (
                    "task_id", "instruct_prompt", "complete_prompt", "code_prompt",
                    "entry_point", "libs", "test", "canonical_solution",
                )
            }
            for task_id, task in dataset.items()
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload))
    print(f"Wrote {len(dataset)} tasks to {output}; hash={payload['hash']}")


if __name__ == "__main__":
    main()
