"""Command line entry point: ``uv run lesionlab <command>``."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from lesionlab.config import N_FOLDS, REPO_ROOT, data_dir
from lesionlab.data.metadata import load_ham
from lesionlab.data.splits import add_inner_validation, assign_folds
from lesionlab.models.nets import ARMS

SPLIT_FILE = REPO_ROOT / "splits" / "ham10000_folds.csv"
INNER_FILE = REPO_ROOT / "splits" / "inner_validation.csv"
PAIRS_FILE = REPO_ROOT / "splits" / "duplicate_pairs.csv"


def ham_with_folds(data: Path) -> pd.DataFrame:
    """HAM10000 metadata plus the committed lesion groups and folds."""
    meta = load_ham(data / "raw")
    split = pd.read_csv(SPLIT_FILE)
    merged = meta.merge(split, on=["image_id", "lesion_id"], how="left", validate="one_to_one")
    if merged["fold"].isna().any() or len(split) != len(meta):
        raise ValueError(f"{SPLIT_FILE.name} does not match the metadata")
    # From here on "lesion" means the real lesion, also where the dataset gave it two IDs.
    merged = merged.rename(columns={"lesion_id": "ham_lesion_id", "scored_as": "lesion_id"})
    return add_inner_validation(merged.astype({"fold": int}), pd.read_csv(INNER_FILE))


def cmd_download(args: argparse.Namespace) -> None:
    from lesionlab.data.download import TEST_FILES, TRAIN_FILES, fetch

    fetch(TRAIN_FILES + (TEST_FILES if args.test_set else ()), args.data / "raw")


def cmd_prepare(args: argparse.Namespace) -> None:
    from lesionlab.data.images import HAM_ZIPS, build_cache

    meta = load_ham(args.data / "raw")
    out = args.data / "cache" / "ham_256.npy"
    build_cache([args.data / "raw" / z for z in HAM_ZIPS], meta["image_id"].tolist(), out)
    print(f"wrote {out}")


def cmd_overview(args: argparse.Namespace) -> None:
    from lesionlab.evaluate.plots import dataset_overview

    meta = load_ham(args.data / "raw")
    print(dataset_overview(meta, REPO_ROOT / "results" / "eda" / "dataset_overview.png"))


def cmd_duplicates(args: argparse.Namespace) -> None:
    """Compare every training and test photo. Reads pixels and lesion IDs, never a diagnosis."""
    from lesionlab.data.duplicates import all_features, find_pairs, hidden_pairs
    from lesionlab.data.images import open_cache
    from lesionlab.evaluate.final_test import test_images

    lesion = load_ham(args.data / "raw").set_index("image_id")["lesion_id"]
    ham = open_cache(args.data / "cache" / "ham_256.npy", lesion.index.tolist())
    test, test_ids = test_images(args.data)
    pairs = find_pairs(all_features([*ham, *test]), workers=args.workers)
    hidden = hidden_pairs(pairs, [*lesion.index, *test_ids], lesion)
    hidden.to_csv(PAIRS_FILE, index=False, lineterminator="\n")
    print(f"{len(hidden)} photo pairs may show one lesion under two IDs; see {PAIRS_FILE}")


def cmd_split(args: argparse.Namespace) -> None:
    from lesionlab.data.duplicates import add_groups

    meta = add_groups(load_ham(args.data / "raw"), pd.read_csv(PAIRS_FILE))
    meta["fold"] = assign_folds(meta)
    SPLIT_FILE.parent.mkdir(exist_ok=True)
    columns = ["image_id", "lesion_id", "group_id", "scored_as", "fold"]
    meta[columns].to_csv(SPLIT_FILE, index=False, lineterminator="\n")
    print(pd.crosstab(meta["fold"], meta["dx"]))


def cmd_train(args: argparse.Namespace) -> None:
    from lesionlab.data.images import open_cache
    from lesionlab.train.loop import run_fold

    meta = ham_with_folds(args.data)
    images = open_cache(args.data / "cache" / "ham_256.npy", meta["image_id"].tolist())
    for arm in args.arms:
        for k in args.folds:
            run_fold(arm, k, meta, images, args.runs, workers=args.workers)


def cmd_time(args: argparse.Namespace) -> None:
    """Measure speed only. No loss or score is printed, so this cannot leak a result."""
    import tempfile

    from lesionlab.data.images import open_cache
    from lesionlab.train.loop import Recipe, run_fold

    meta = ham_with_folds(args.data)
    images = open_cache(args.data / "cache" / "ham_256.npy", meta["image_id"].tolist())
    recipe, quick = Recipe(), Recipe(learning_rates=(3e-4,), max_epochs=2)
    total = 0.0
    for arm in args.arms:
        with tempfile.TemporaryDirectory() as tmp:
            folder = run_fold(arm, 0, meta, images, Path(tmp), quick, workers=args.workers)
            seconds = pd.read_csv(folder / "history.csv")["seconds"].iloc[-1]
        longest = seconds * recipe.max_epochs * len(recipe.learning_rates) * N_FOLDS / 3600
        total += longest
        print(f"{arm}: {seconds:.0f} s per epoch, at most {longest:.1f} h for all folds")
    print(f"total: at most {total:.1f} h; early stopping usually makes it shorter")


def cmd_report(args: argparse.Namespace) -> None:
    from lesionlab.evaluate import report
    from lesionlab.evaluate.analysis import fold_row, load_cv

    meta = ham_with_folds(args.data)
    scored, per_fold = {}, []
    for arm in (a for a in ARMS if (args.runs / a).exists()):
        scored[arm], rules, folds = load_cv(args.runs / arm, meta)
        per_fold += [fold_row(k, *pair) for k, pair in enumerate(zip(folds, rules, strict=True))]
    if not scored:
        raise SystemExit(f"no finished runs in {args.runs}")
    report.write(scored, args.out, {"per_fold": per_fold})
    print((args.out / "tables.md").read_text(encoding="utf-8"))


def cmd_final_test(args: argparse.Namespace) -> None:
    from lesionlab.evaluate.final_test import run

    run(REPO_ROOT, args.data, args.runs, ham_with_folds(args.data), args.reason)
    print((REPO_ROOT / "results" / "final_test" / "tables.md").read_text(encoding="utf-8"))


def cmd_clusters(args: argparse.Namespace) -> None:
    from lesionlab.evaluate.clusters import run

    run(REPO_ROOT, args.data, ham_with_folds(args.data), args.reason)
    print((REPO_ROOT / "results" / "clusters" / "tables.md").read_text(encoding="utf-8"))


def cmd_intake_dev(args: argparse.Namespace) -> None:
    from lesionlab.intake.compare import describe, run

    summary, fields = run("dev", args.data, args.azure, args.data / "intake" / "dev" / "results")
    wrong = fields[~fields["right"]]
    print(wrong.drop(columns="right").to_string(index=False) if len(wrong) else "no wrong fields")
    print(describe(summary))


def cmd_intake_compare(args: argparse.Namespace) -> None:
    from lesionlab.evaluate.testlock import DOCUMENT_TEST, open_test_set
    from lesionlab.intake.compare import describe, run

    open_test_set(REPO_ROOT, args.reason, DOCUMENT_TEST)
    summary, _ = run("eval", args.data, args.azure, REPO_ROOT / "results" / "intake")
    print(describe(summary))


def cmd_gradcam(args: argparse.Namespace) -> None:
    from lesionlab.data.images import open_cache
    from lesionlab.evaluate.explain import run

    meta = ham_with_folds(args.data)
    images = open_cache(args.data / "cache" / "ham_256.npy", meta["image_id"].tolist())
    print(run(meta, images, args.runs, args.out).to_string(index=False))


def cmd_db_env(args: argparse.Namespace) -> None:
    from lesionlab.store.db import ENV_FILE, write_env

    added = write_env()
    print(f"{ENV_FILE}: {'added ' + ', '.join(added) if added else 'already complete'}")


def cmd_db_setup(args: argparse.Namespace) -> None:
    """Create the tables and store the cross-validation results. Safe to run again."""
    import getpass
    from contextlib import closing

    from lesionlab.evaluate.analysis import load_cv
    from lesionlab.store import db

    db.create_database(db.setting("LESIONLAB_DB_NAME", "lesionlab"))
    with closing(db.connect(owner=True)) as owner:
        db.create_tables(owner)
    meta, actor = ham_with_folds(args.data), f"cli:{getpass.getuser()}"
    with closing(db.connect()) as conn:
        print(f"lesions added: {db.add_lesions(conn, meta, actor)}")
        for arm in (a for a in ARMS if (args.runs / a).exists()):
            scored, rules, _ = load_cv(args.runs / arm, meta)
            model = db.add_model(conn, scored, rules, args.code, actor)
            print(f"{arm}: {'already stored' if model is None else f'stored as model {model}'}")


def cmd_airflow_setup(args: argparse.Namespace) -> None:
    """Databases for Airflow: one for itself, and one for a retraining run of its own."""
    from contextlib import closing

    from lesionlab.store import db

    if db.write_env():
        print("added what was missing to .env")
    for name in ("airflow", "lesionlab_airflow"):
        db.create_database(name)
    with closing(db.connect(owner=True, database="lesionlab_airflow")) as owner:
        db.create_tables(owner)
        print(f"lesions added: {db.add_lesions(owner, ham_with_folds(args.data), 'airflow-setup')}")
    db.grant_all("airflow")


def cmd_db_check(args: argparse.Namespace) -> None:
    """Count the results in SQL and stop with an error if they differ from the published report."""
    import json
    from contextlib import closing

    from lesionlab.store import db

    with closing(db.connect()) as conn:
        counts = db.melanoma_counts(conn, args.code)
    print(counts.to_string())
    report = json.loads(args.metrics.read_text(encoding="utf-8"))["arms"]
    wrong = [
        arm
        for arm, m in report.items()
        if arm not in counts.index
        or counts.loc[arm, "missed"] != m["melanomas_missed"]
        or counts.loc[arm, "false_alarms"] != m["false_alarms"]
        or counts.loc[arm, ["found", "missed"]].sum() != m["melanoma_lesions"]
        or counts.loc[arm].sum() != m["lesions"]
    ]
    if wrong:
        raise SystemExit(f"MySQL and {args.metrics} disagree for: {', '.join(wrong)}")
    print(f"matches {args.metrics}")


def cmd_same_job(args: argparse.Namespace) -> None:
    import json

    from lesionlab.evaluate.same_job import compare

    result = compare(args.first, args.second, ham_with_folds(args.data))
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=2))


def cmd_features(args: argparse.Namespace) -> None:
    from lesionlab.data.images import open_cache
    from lesionlab.retrain.features import extract, imagenet_body, save

    ids = load_ham(args.data / "raw")["image_id"].tolist()
    images = open_cache(args.data / "cache" / "ham_256.npy", ids)
    print(save(args.data / "cache" / "features_imagenet.npy", extract(imagenet_body(), images)))


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="lesionlab", description=__doc__)
    p.add_argument("--data", type=Path, default=data_dir())
    sub = p.add_subparsers(required=True)

    s = sub.add_parser("download", help="fetch HAM10000 from Harvard Dataverse")
    s.add_argument("--test-set", action="store_true", help="also fetch the locked test set")
    s.set_defaults(run=cmd_download)

    s = sub.add_parser("prepare", help="resize all training images once")
    s.set_defaults(run=cmd_prepare)

    s = sub.add_parser("overview", help="draw the dataset figure")
    s.set_defaults(run=cmd_overview)

    s = sub.add_parser("duplicates", help="find one lesion filed under two IDs (slow, run once)")
    s.add_argument("--workers", type=int, default=8)
    s.set_defaults(run=cmd_duplicates)

    s = sub.add_parser("split", help="write the lesion-grouped folds")
    s.set_defaults(run=cmd_split)

    s = sub.add_parser("train", help="train arms on folds; finished folds are skipped")
    s.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS))
    s.add_argument("--folds", nargs="+", type=int, default=list(range(N_FOLDS)))
    s.add_argument("--runs", type=Path, default=Path("runs"))
    s.add_argument("--workers", type=int, default=2)
    s.set_defaults(run=cmd_train)

    s = sub.add_parser("time", help="measure training speed without showing any score")
    s.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS))
    s.add_argument("--workers", type=int, default=2)
    s.set_defaults(run=cmd_time)

    s = sub.add_parser("report", help="cross-validation tables and figures from saved logits")
    s.add_argument("--runs", type=Path, default=Path("runs"))
    s.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "cv")
    s.set_defaults(run=cmd_report)

    s = sub.add_parser("gradcam", help="show where the pretrained network looks (exploratory)")
    s.add_argument("--runs", type=Path, default=Path("runs"))
    s.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "gradcam")
    s.set_defaults(run=cmd_gradcam)

    s = sub.add_parser("db-env", help="write random local database passwords to .env")
    s.set_defaults(run=cmd_db_env)

    s = sub.add_parser("db-setup", help="create the MySQL tables and store the saved results")
    s.add_argument("--runs", type=Path, default=Path("runs"))
    s.add_argument("--code", default="eval-plan-v1", help="code version that made the runs")
    s.set_defaults(run=cmd_db_setup)

    s = sub.add_parser("db-check", help="recount the published results in SQL")
    s.add_argument("--code", default="eval-plan-v1")
    s.add_argument("--metrics", type=Path, default=REPO_ROOT / "results" / "cv" / "metrics.json")
    s.set_defaults(run=cmd_db_check)

    s = sub.add_parser("airflow-setup", help="prepare the databases that Airflow needs")
    s.set_defaults(run=cmd_airflow_setup)

    s = sub.add_parser("same-job", help="compare one fold trained in two places")
    s.add_argument("first", type=Path)
    s.add_argument("second", type=Path)
    s.add_argument("--out", type=Path, required=True)
    s.set_defaults(run=cmd_same_job)

    s = sub.add_parser("features", help="turn every training photo into 512 ImageNet numbers")
    s.set_defaults(run=cmd_features)

    s = sub.add_parser("final-test", help="score the locked test set once")
    s.add_argument("--runs", type=Path, default=Path("runs"))
    s.add_argument("--reason", help="required for any repeat; must be disclosed")
    s.set_defaults(run=cmd_final_test)

    s = sub.add_parser("clusters", help="compare photo clusters with the diagnoses, once")
    s.add_argument("--reason", help="required for any repeat; must be disclosed")
    s.set_defaults(run=cmd_clusters)

    s = sub.add_parser("intake-dev", help="read the synthetic development reports and list misses")
    s.add_argument("--azure", metavar="ENDPOINT", help="also read them with Azure")
    s.set_defaults(run=cmd_intake_dev)

    s = sub.add_parser("intake-compare", help="run the locked document comparison once")
    s.add_argument("--azure", metavar="ENDPOINT", required=True)
    s.add_argument("--reason", help="required for any repeat; must be disclosed")
    s.set_defaults(run=cmd_intake_compare)
    return p


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
