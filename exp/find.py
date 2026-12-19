"""Throwaway: save vectors of the passages (three ways to label them) and the practice questions."""
from pathlib import Path
import numpy as np
from lesionlab.assistant import models, passages, questions
ps, qs = passages.load(), questions.load("dev")
ways = {
    "title": [p.shown for p in ps],
    "publisher": [f"{p.publisher}: {p.shown}" for p in ps],
    "heading": [f"{p.heading}\n{p.text}" for p in ps],
}
out = Path("out/find"); out.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out / "vectors.npz", q=models.embed([q.ask for q in qs], "query").astype("f4"),
                    **{k: models.embed(v, "document").astype("f4") for k, v in ways.items()})
