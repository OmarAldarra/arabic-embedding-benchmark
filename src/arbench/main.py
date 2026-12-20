"""Command line: the entry point of the benchmark.

    arbench run                                  every model in the models file on every task
    arbench run --models e5-base --suites synthetic   a subset (names as in the config files)
    arbench report                               results tables and leaderboard from results/
    arbench validate                             reproduce published scores (configs/validation.yaml)
    arbench list                                 the models and tasks the config selects

Every command takes --config FILE (default configs/benchmark.yaml) and --set key.sub=value.
"""
import argparse
import logging
import sys

from arbench.helpers.config import load_config, read_yaml

log = logging.getLogger("arbench")
NOISY_LOGGERS = ("httpx", "httpx2", "httpcore", "huggingface_hub", "sentence_transformers", "transformers",
                 "datasets", "urllib3", "filelock", "mteb")


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


def split_names(text: str | None) -> list[str] | None:
    """"e5-small, bge-m3" -> ["e5-small", "bge-m3"]; nothing -> None (= all)."""
    return [x.strip() for x in text.split(",") if x.strip()] if text else None


def select_models(cfg: dict, names: list[str] | None) -> list[dict]:
    models = read_yaml(cfg["models_file"])["models"]
    for model in models:
        model.setdefault("name", model["model"])
    if names:
        unknown = set(names) - {m["name"] for m in models}
        if unknown:
            raise SystemExit(f"Unknown model(s) {sorted(unknown)}; names in {cfg['models_file']}: "
                             f"{[m['name'] for m in models]}")
        models = [m for m in models if m["name"] in names]
    return models


def selected_suites(cfg: dict, tasks_cfg: dict, names: list[str] | None) -> list[str]:
    suites = names or cfg.get("suites") or list(tasks_cfg["suites"])
    unknown = set(suites) - set(tasks_cfg["suites"])
    if unknown:
        raise SystemExit(f"Unknown suite(s) {sorted(unknown)}; suites: {list(tasks_cfg['suites'])}")
    return suites


def parse_args(argv: list[str] | None):
    parser = argparse.ArgumentParser(prog="arbench", description="Arabic-first embedding benchmark")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("run", "evaluate models"), ("report", "build the results tables"),
                       ("validate", "reproduce published scores"), ("list", "show selected models and tasks")):
        sub = commands.add_parser(name, help=text)
        sub.add_argument("--config", default="configs/validation.yaml" if name == "validate" else "configs/benchmark.yaml")
        sub.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
        if name in ("run", "list", "validate"):
            sub.add_argument("--models", help="comma-separated model names (default: all in the models file)")
            sub.add_argument("--suites", help="comma-separated suites (default: all in the config)")
            sub.add_argument("--tasks", help="comma-separated task names, to run only some tasks")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    setup_logging()

    cfg = load_config(args.config, args.set)
    tasks_cfg = read_yaml(cfg["tasks_file"])
    suites = selected_suites(cfg, tasks_cfg, split_names(getattr(args, "suites", None)))

    if args.command == "report":
        from arbench.controllers import ReportController

        path = ReportController(cfg, tasks_cfg, suites).write()
        print(path.read_text(encoding="utf-8"))
        log.info("Wrote %s, summary.csv and scores_all.csv", path)
        return

    models = select_models(cfg, split_names(args.models))
    if args.command == "list":
        print("Models:", ", ".join(m["name"] for m in models))
        for suite in suites:
            s = tasks_cfg["suites"][suite]
            print(f"{suite} (weight {s.get('weight', 0)}, metric {s['main_metric']}):")
            for t in s["tasks"]:
                print(f"   {t['name']}  subsets={t.get('subsets', 'all')} splits={t.get('splits', 'default')}")
        return

    from arbench.controllers import EvaluationController, ReportController, ValidationController
    from arbench.stores.tasks import TaskProviderFactory

    specs = TaskProviderFactory().build_tasks(tasks_cfg, suites, split_names(args.tasks))
    records = EvaluationController(cfg).run_benchmark(models, specs)

    if args.command == "validate":
        validation = ValidationController(cfg)
        rows = validation.compare(records)
        path = validation.write(rows, records[0]["run"]["environment"] if records else None)
        print(path.read_text(encoding="utf-8"))
        if not all(r["ok"] for r in rows):
            sys.exit(1)
        return

    path = ReportController(cfg, tasks_cfg, suites).write()
    log.info("Leaderboard: %s", path)


if __name__ == "__main__":
    main()
