#!/usr/bin/env python3
"""Run a mirrored comparison of one-slot schedules and two-slot eviction policies."""
from work_reuse_host import HERE, launch, options

ORDER = ["01-fifo", "02-grouped", "03-lru", "04-ahead",
         "05-ahead", "06-lru", "07-grouped", "08-fifo"]
PLAN = HERE.parents[1] / "results/queue-slots-plan.json"
SHA = "4c6e7722428818fc7d079b5e90fbddb2adf7b1327563d97180e6e3df2ed1056b"

if __name__ == "__main__":
    launch(options(PLAN, SHA), order=ORDER, runner="queue_slots.py",
           dependencies=dict(reuse="work_reuse.py", policy="queue_policy.py"))
