from dataclasses import dataclass, field


@dataclass
class TaskSpec:
    """One task of one suite, as listed in configs/tasks.yaml, with the MTEB task object to run."""

    suite: str
    name: str
    main_metric: str
    task: object                      # an mteb AbsTask
    subsets: list[str] | None = None  # None = all subsets the task has
    splits: list[str] | None = None
    source: str = "mteb"              # TaskSourceEnum value: "mteb" or "local"
    notes: dict = field(default_factory=dict)
