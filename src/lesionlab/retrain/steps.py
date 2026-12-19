"""The steps for one batch: receive, check, train, decide.

Each step looks up what it needs in MySQL and MLflow, so it can run in its own process. Each can
also run twice: if the work is already done, it changes nothing. That is what makes retries safe.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pymysql.connections import Connection

from lesionlab.config import N_BOOTSTRAP
from lesionlab.retrain.head import Comparison, Head, compare, decide, lesion_risk, train
from lesionlab.retrain.registry import Registry
from lesionlab.retrain.schedule import GATE_FOLD, Batch, problems
from lesionlab.store.db import audit, transaction

ACTOR = "retrain"


@dataclass(frozen=True)
class Photos:
    """Row i of ``features`` and ``pixels`` is the photo with lesion ``lesion[i]``."""

    lesion: np.ndarray
    features: np.ndarray
    pixels: np.ndarray

    def of(self, lesion_ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Features of these lesions' photos, and each photo's position in ``lesion_ids``."""
        number = pd.Series(np.arange(len(lesion_ids)), index=lesion_ids)
        owner = pd.Series(self.lesion).map(number)
        rows = np.flatnonzero(owner.notna())
        return self.features[rows], owner.iloc[rows].to_numpy(int)

    def unreadable(self, lesion_ids: list[str]) -> set[str]:
        """Lesions with no photo, or with a photo that is one flat colour."""
        wanted = set(lesion_ids)
        rows = [i for i, name in enumerate(self.lesion) if name in wanted]
        bad = {self.lesion[i] for i in rows if np.ptp(self.pixels[i]) == 0}
        return bad | (wanted - {self.lesion[i] for i in rows})


class Steps:
    def __init__(
        self,
        conn: Connection,
        registry: Registry,
        photos: Photos,
        n_resamples: int = N_BOOTSTRAP,
    ) -> None:
        self.conn, self.registry, self.photos = conn, registry, photos
        self.n_resamples = n_resamples

    def _rows(self, sql: str, *args) -> list[tuple]:
        with self.conn.cursor() as cur:
            cur.execute(sql, args)
            rows = list(cur.fetchall())
        self.conn.commit()  # end the read, so the next one sees other programs' changes
        return rows

    def decision(self, batch_id: str) -> str | None:
        found = self._rows("SELECT decision FROM batch_decisions WHERE batch_id = %s", batch_id)
        return found[0][0] if found else None

    def _log_once(self, action: str, subject: str, **details) -> None:
        sql = "SELECT 1 FROM audit_log WHERE actor = %s AND action = %s AND subject = %s"
        if not self._rows(sql, ACTOR, action, subject):
            with transaction(self.conn) as cur:
                audit(cur, ACTOR, action, subject, **details)

    def receive(self, batch: Batch, position: int) -> None:
        """Store the delivery exactly as it came."""
        if self._rows("SELECT 1 FROM batches WHERE batch_id = %s", batch.batch_id):
            return
        waiting = self._rows(
            "SELECT b.batch_id FROM batches b LEFT JOIN batch_decisions d USING (batch_id) "
            "WHERE d.batch_id IS NULL"
        )
        if waiting:
            raise RuntimeError(f"{waiting[0][0]} has no decision yet; batches go one at a time")
        with transaction(self.conn) as cur:
            cur.execute(
                "INSERT INTO batches (batch_id, position) VALUES (%s, %s)",
                (batch.batch_id, position),
            )
            cur.executemany(
                "INSERT INTO batch_lesions VALUES (%s, %s, %s, %s)",
                [
                    (batch.batch_id, i, r.lesion_id, r.label)
                    for i, r in enumerate(batch.lesions.itertuples(index=False))
                ],
            )
            audit(cur, ACTOR, "received", batch.batch_id, lesions=len(batch.lesions))

    def _delivered(self, batch_id: str) -> pd.DataFrame:
        rows = self._rows(
            "SELECT lesion_id, label FROM batch_lesions WHERE batch_id = %s ORDER BY line", batch_id
        )
        if not rows:
            raise LookupError(f"{batch_id} was never received")
        return pd.DataFrame(rows, columns=["lesion_id", "label"])

    def _training(self) -> pd.DataFrame:
        rows = self._rows("SELECT lesion_id, label, batch_id FROM training_lesions")
        return pd.DataFrame(rows, columns=["lesion_id", "label", "batch_id"])

    def check(self, batch_id: str) -> bool:
        """True if the batch may be used. A refusal is recorded as the decision."""
        done = self.decision(batch_id)
        if done:
            return done != "refused"
        batch, have = self._delivered(batch_id), self._training()
        fold = dict(self._rows("SELECT lesion_id, fold FROM lesions"))
        first = have[have["batch_id"] == "start"]
        found = problems(
            batch,
            pd.Series(fold),
            set(have["lesion_id"]),
            self.photos.unreadable([i for i in batch["lesion_id"] if i in fold]),
            float((first["label"] == "mel").mean()) if len(first) else None,
        )
        self._log_once("checked", batch_id, problems=found)
        if found:
            with transaction(self.conn) as cur:
                self._record(cur, batch_id, "refused", "; ".join(found), {"problems": found})
        return not found

    def train(self, batch_id: str) -> int:
        """Train on every accepted lesion plus this batch. Returns the model version."""
        if not self.check(batch_id):
            raise RuntimeError(f"{batch_id} was refused and must not be trained on")
        version = self.registry.version_for(batch_id)
        if version is None:
            version = self.registry.add(batch_id, self._fit(batch_id))
        self._log_once("trained", batch_id, version=version)
        return version

    def _fit(self, batch_id: str) -> Head:
        lesions = pd.concat([self._training(), self._delivered(batch_id)], ignore_index=True)
        # Sorted, so the result does not depend on the order in which rows come back.
        lesions = lesions.sort_values("lesion_id", ignore_index=True)
        x, owner = self.photos.of(lesions["lesion_id"].tolist())
        return train(x, owner, (lesions["label"] == "mel").to_numpy())

    def risks(self, head: Head, fold: int) -> tuple[np.ndarray, np.ndarray]:
        """Melanoma risk and truth for every lesion of a fold that is never trained on."""
        rows = self._rows(
            "SELECT lesion_id, label FROM lesions WHERE fold = %s ORDER BY lesion_id", fold
        )
        x, owner = self.photos.of([r[0] for r in rows])
        melanoma = np.array([r[1] == "mel" for r in rows])
        return lesion_risk(head.photo_risk(x), owner, len(rows)), melanoma

    def compare(self, old: int, new: int, fold: int) -> Comparison:
        a, melanoma = self.risks(self.registry.load(old), fold)
        b, _ = self.risks(self.registry.load(new), fold)
        return compare(a, b, melanoma, self.n_resamples)

    def decide(self, batch_id: str) -> str:
        """Compare on the gate, apply the rule, and move the champion label if the rule says so."""
        done = self.decision(batch_id)
        if done is None:
            new, old = self.registry.version_for(batch_id), self.registry.champion()
            if new is None:
                raise LookupError(f"no model was trained for {batch_id}")
            if old is None:
                done, reason, details = "first", "there was no model before", {}
            else:
                result = self.compare(old, new, GATE_FOLD)
                done, reason = decide(result)
                details = {"old_version": old, **result.as_dict()}
                self.registry.log(
                    new, {"gate_log_loss": result.new_loss, "gate_recall": result.new_recall}
                )
            wins = done in ("first", "promoted")
            with transaction(self.conn) as cur:
                self._record(
                    cur,
                    batch_id,
                    done,
                    reason,
                    {"new_version": new, **details},
                    new if wins else old,
                )
                if done != "set_aside":
                    cur.execute(
                        "INSERT INTO training_lesions (lesion_id, fold, label, batch_id) "
                        "SELECT b.lesion_id, l.fold, b.label, b.batch_id FROM batch_lesions b "
                        "JOIN lesions l USING (lesion_id) WHERE b.batch_id = %s",
                        (batch_id,),
                    )
        self._move_label()
        return done

    def _record(self, cur, batch_id, decision, reason, details, champion=None) -> None:
        cur.execute(
            "INSERT INTO batch_decisions (batch_id, decision, reason, champion_after, details) "
            "VALUES (%s, %s, %s, %s, %s)",
            (batch_id, decision, reason, champion, json.dumps(details)),
        )
        audit(cur, ACTOR, decision, batch_id, reason=reason, champion=champion)

    def _move_label(self) -> None:
        """Carry out the latest decision, once. A retry finishes it if a step died before this."""
        batch_id, decision, champion = self._rows(
            "SELECT batch_id, decision, champion_after FROM batch_decisions JOIN batches "
            "USING (batch_id) ORDER BY position DESC LIMIT 1"
        )[0]
        sql = "SELECT 1 FROM audit_log WHERE action = 'label-moved' AND subject = %s"
        if decision in ("first", "promoted") and not self._rows(sql, batch_id):
            self.registry.set_champion(champion)
            self._log_once("label-moved", batch_id, champion=champion)

    def set_champion(self, version: int, person: str, reason: str) -> None:
        """A person overrules the rule. This is logged, and no retry undoes it."""
        before = self.registry.champion()
        self.registry.load(version)  # an unknown version stops here
        with transaction(self.conn) as cur:
            audit(cur, person, "champion-by-hand", str(version), before=before, reason=reason)
        self.registry.set_champion(version)

    def history(self) -> pd.DataFrame:
        """One row per batch, in order of arrival."""
        rows = self._rows(
            "SELECT b.batch_id, COUNT(l.line), SUM(l.label = 'mel'), d.decision, d.reason, "
            "d.champion_after, d.details FROM batches b JOIN batch_lesions l USING (batch_id) "
            "LEFT JOIN batch_decisions d USING (batch_id) GROUP BY b.batch_id ORDER BY b.position"
        )
        out = []
        for batch_id, n, melanomas, decision, reason, champion, details in rows:
            d = json.loads(details) if details else {}
            gap = d.get("difference", {})
            out.append(
                {
                    "batch": batch_id,
                    "lesions": n,
                    "melanomas": int(melanomas),
                    "decision": decision,
                    "reason": reason,
                    "new_version": d.get("new_version"),
                    "champion_after": champion,
                    "old_log_loss": d.get("old_loss"),
                    "new_log_loss": d.get("new_loss"),
                    "difference": gap.get("estimate"),
                    "low": gap.get("low"),
                    "high": gap.get("high"),
                    "old_recall": d.get("old_recall"),
                    "new_recall": d.get("new_recall"),
                }
            )
        whole = {"new_version": "Int64", "champion_after": "Int64"}
        return pd.DataFrame(out).astype(whole)

    def process(self, batch: Batch, position: int) -> str:
        """All steps in order, with plain Python."""
        self.receive(batch, position)
        if not self.check(batch.batch_id):
            return "refused"
        self.train(batch.batch_id)
        return self.decide(batch.batch_id)
