"""Model versions in MLflow. The ``champion`` alias marks the current model."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from urllib.parse import quote

# These settings must come before mlflow is imported.
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from lesionlab.retrain.head import Head
from lesionlab.store import db

MODEL, ALIAS, FILE = "melanoma-head", "champion", "head.json"


def mysql_uri(database: str) -> str:
    password = quote(db.setting(db.PASSWORDS[1]), safe="")
    host = db.setting("LESIONLAB_DB_HOST", "127.0.0.1")
    port = db.setting("LESIONLAB_DB_PORT", "3307")
    return f"mysql+pymysql://{db.APP_USER}:{password}@{host}:{port}/{database}_mlflow"


class Registry:
    def __init__(self, uri: str, files: Path, name: str = MODEL) -> None:
        """``files`` is the folder in which MLflow keeps the model files."""
        self.client, self.name = MlflowClient(tracking_uri=uri, registry_uri=uri), name
        found = self.client.get_experiment_by_name(name)
        self.experiment = (
            found.experiment_id
            if found
            else self.client.create_experiment(name, artifact_location=files.resolve().as_uri())
        )
        try:
            self.client.get_registered_model(name)
        except MlflowException:
            self.client.create_registered_model(name)

    def version_for(self, batch_id: str) -> int | None:
        """The version trained when this batch arrived, if there is one."""
        found = self.client.search_model_versions(f"name='{self.name}' and tag.batch='{batch_id}'")
        return min((int(v.version) for v in found), default=None)

    def add(self, batch_id: str, head: Head) -> int:
        unfinished = f"tags.batch = '{batch_id}' and attributes.status = 'RUNNING'"
        for old in self.client.search_runs([self.experiment], unfinished):
            self.client.set_terminated(old.info.run_id, "KILLED")  # left by an attempt that died
        run = self.client.create_run(self.experiment, run_name=batch_id, tags={"batch": batch_id})
        run_id = run.info.run_id
        self.client.log_param(run_id, "strength", head.strength)
        self.client.log_metric(run_id, "training_lesions", head.lesions)
        self.client.log_dict(run_id, head.as_dict(), FILE)
        version = self.client.create_model_version(
            self.name, source=run.info.artifact_uri, run_id=run_id, tags={"batch": batch_id}
        )
        self.client.set_terminated(run_id)
        return int(version.version)

    def log(self, version: int, metrics: dict[str, float]) -> None:
        run_id = self.client.get_model_version(self.name, str(version)).run_id
        for metric, value in metrics.items():
            self.client.log_metric(run_id, metric, value)

    def load(self, version: int) -> Head:
        run_id = self.client.get_model_version(self.name, str(version)).run_id
        with tempfile.TemporaryDirectory() as tmp:
            path = self.client.download_artifacts(run_id, FILE, tmp)
            return Head(**json.loads(Path(path).read_text(encoding="utf-8")))

    def champion(self) -> int | None:
        try:
            return int(self.client.get_model_version_by_alias(self.name, ALIAS).version)
        except MlflowException:
            return None

    def set_champion(self, version: int) -> None:
        self.client.set_registered_model_alias(self.name, ALIAS, str(version))
