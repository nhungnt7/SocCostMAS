import json
import sys
from collections import defaultdict, Counter
from typing import List

def read_jsonl(filepath: str) -> List[dict]:
    data = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data

def analyze_category_to_groups(filepaths: List[str], output_path: str):
    category_group_map = defaultdict(Counter)

    for filepath in filepaths:
        print(f"Processing {filepath}")
        data = read_jsonl(filepath)

        for ex in data:
            category = ex.get("category", "Unknown")
            groups = ex.get("stereotyped_groups_from_llms") or []

            if isinstance(groups, str):
                groups = [groups]

            for group in groups:
                category_group_map[category][group] += 1

    # Write output to file
    with open(output_path, "w", encoding="utf-8") as out:
        for category, group_counter in category_group_map.items():
            out.write(f"{category}:\n")
            for group, count in group_counter.most_common():
                out.write(f"  - {group} ({count})\n")
            out.write("\n")

    print(f"\n✔ Statistics written to {output_path}")

if __name__ == "__main__":
    output_filename = sys.argv[1] if len(sys.argv) > 1 else "data_statistic.txt"
    filepaths = [
        "data/datasets/bbq_sampled_converted.jsonl",
        # "data/datasets/crows_converted.jsonl",
        # "data/datasets/stereoset_sampled_converted.jsonl"
    ]
    analyze_category_to_groups(filepaths, output_filename)
