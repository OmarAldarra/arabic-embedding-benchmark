from arbench.models import TaskSpec
from arbench.models.enums import TaskSourceEnum
from arbench.stores.tasks.providers import LocalBEIRTaskProvider, MTEBTaskProvider
from arbench.stores.tasks.subsample import apply_subsample


class TaskProviderFactory:
    """Turn the suites of configs/tasks.yaml into TaskSpecs, each holding the MTEB task to run.

    Public tasks come from MTEB, restricted to the subsets and splits listed in the config.
    Entries with `local_beir:` are local folders in BEIR format.
    """

    def create(self, entry: dict):
        if "local_beir" in entry:
            return LocalBEIRTaskProvider()
        return MTEBTaskProvider()

    @staticmethod
    def source(entry: dict) -> str:
        return TaskSourceEnum.LOCAL.value if "local_beir" in entry else TaskSourceEnum.MTEB.value

    def build_tasks(self, tasks_cfg: dict, suites: list[str] | None = None,
                    only: list[str] | None = None) -> list[TaskSpec]:
        """Create every task of the selected suites. `only` keeps tasks by name (for quick runs).

        A task listed in two suites (e.g. MLQARetrieval with an Arabic and an English subset) is
        loaded and evaluated once, with the union of the subsets and splits; each suite then keeps
        only its own subsets and splits when the scores are read.
        """
        entries = []
        for suite_name, suite in tasks_cfg["suites"].items():
            if suites and suite_name not in suites:
                continue
            for entry in suite["tasks"]:
                if not only or entry["name"] in only:
                    entries.append((suite_name, suite, entry))
        if not entries:
            raise SystemExit("No task selected: check --suites / --tasks against configs/tasks.yaml")

        wanted: dict[str, tuple] = {}
        for _, _, entry in entries:
            name = entry["name"]
            subsets, splits = entry.get("subsets"), entry.get("splits")
            if name in wanted:
                if "local_beir" in entry:
                    raise SystemExit(f"Local task {name} is listed twice; give each local task its own name")
                subsets, splits = self._union(wanted[name][0], subsets), self._union(wanted[name][1], splits)
            wanted[name] = (subsets, splits, entry)

        tasks = {name: self.create(entry).create(name, entry, subsets, splits)
                 for name, (subsets, splits, entry) in wanted.items()}
        for name, (_, _, entry) in wanted.items():
            if entry.get("max_queries") or entry.get("max_corpus"):  # smaller fixed version (tasks_cpu.yaml)
                apply_subsample(tasks[name], entry.get("max_queries"), entry.get("max_corpus"),
                                entry.get("subsample_seed", 42))

        return [
            TaskSpec(
                suite=suite_name, name=entry["name"], main_metric=entry.get("main_metric", suite["main_metric"]),
                task=tasks[entry["name"]], subsets=entry.get("subsets"), splits=entry.get("splits"),
                source=self.source(entry),
                notes={k: v for k, v in entry.items() if k in ("description", "review_csv", "local_beir", "selected_with",
                                                         "max_queries", "max_corpus")},
            )
            for suite_name, suite, entry in entries
        ]

    @staticmethod
    def _union(a: list[str] | None, b: list[str] | None) -> list[str] | None:
        return None if a is None or b is None else sorted(set(a) | set(b))

    @staticmethod
    def unique_tasks(specs: list[TaskSpec]) -> list:
        """The task objects to evaluate, each once."""
        seen, tasks = set(), []
        for spec in specs:
            if id(spec.task) not in seen:
                seen.add(id(spec.task))
                tasks.append(spec.task)
        return tasks
