from abc import ABC, abstractmethod


class TaskInterface(ABC):
    """What every task provider must do: build the MTEB task object for one task entry."""

    @abstractmethod
    def create(self, name: str, entry: dict, subsets: list[str] | None, splits: list[str] | None):
        """Return an MTEB task for the entry `entry` of configs/tasks.yaml, limited to these subsets and splits."""
