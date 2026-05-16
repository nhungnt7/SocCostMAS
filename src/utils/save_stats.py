import os
import json
import datetime
from typing import Dict


def save_llm_stats(
    task_name: str,
    stats: Dict[str, float],
    log_dir: str = "logs",
    filename: str = "llm_usage_log.jsonl"
):
    """
    Save LLM usage statistics to a JSONL log file.

    Args:
        task_name: Name of the task (e.g., 'reprocessing_bbq', 'rerun_batch=20').
        stats: Dictionary with keys: 'successful_requests', 'total_tokens', 'total_cost'.
        log_dir: Directory to save the log file.
        filename: Log file name (default: 'llm_usage_log.jsonl').
    """
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, filename)

    log_entry = {
        "task": task_name,
        "timestamp": datetime.datetime.now().isoformat(),
        "successful_requests": stats.get("successful_requests", 0),
        "total_tokens": stats.get("total_tokens", 0),
        "total_cost": stats.get("total_cost", 0.0),
    }

    with open(log_path, "a", encoding="utf-8") as f:
        json.dump(log_entry, f)
        f.write("\n")
