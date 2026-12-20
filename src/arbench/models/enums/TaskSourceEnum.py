from enum import Enum


class TaskSourceEnum(Enum):
    """Where a task's data comes from."""

    MTEB = "mteb"    # a public task from the MTEB library
    LOCAL = "local"  # a BEIR folder in data/ (the synthetic set)
