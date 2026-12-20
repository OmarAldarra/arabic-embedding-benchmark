from arbench.stores.tasks.TaskInterface import TaskInterface


class MTEBTaskProvider(TaskInterface):
    """A public task from the MTEB library; MTEB downloads its data from the Hugging Face Hub
    at the dataset revision pinned in MTEB, so every run uses the same data."""

    def create(self, name: str, entry: dict, subsets: list[str] | None, splits: list[str] | None):
        import mteb

        return mteb.get_task(name, hf_subsets=subsets, eval_splits=splits)
