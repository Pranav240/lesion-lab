"""The graph in Neo4j: how it is filled, and the one query that walks it.

(Passage)-[:NEXT]->(Passage)            (Passage)-[:IN]->(Section)-[:IN]->(Page)
(Passage)-[:MENTIONS]->(Term)           (Passage)-[:EXPLAINS]->(Term)
(Term)-[:LINKED {how, passage}]->(Term)
"""

from __future__ import annotations

import os
from itertools import pairwise

from neo4j import Driver, GraphDatabase

from lesionlab.graph.search import Library
from lesionlab.graph.terms import Link

ADDRESS = "bolt://localhost:7687"


def connect() -> Driver:
    """The password lives in the environment only."""
    address = os.environ.get("LESIONLAB_GRAPH_ADDRESS", ADDRESS)
    return GraphDatabase.driver(address, auth=("neo4j", os.environ["LESIONLAB_GRAPH_PASSWORD"]))


def fill(driver: Driver, library: Library, links: list[Link]) -> dict[str, int]:
    """Empty the graph and build it again. The same files always give the same graph."""
    passages = [
        {
            "id": p.id,
            "page": p.title,
            "section": f"{p.title} > {p.heading}",
            "holds": sorted(held),
            "spread": max(1, len(held)) ** -0.5,  # a passage that holds many terms says less
        }
        for p, held in zip(library.passages, library.holds, strict=True)
    ]
    beside = [
        {"a": a["id"], "b": b["id"]}
        for a, b in pairwise(passages)
        if a["page"] == b["page"]  # the last passage of a page has no next one
    ]
    terms = [
        {"name": t.name, "rarity": library.rarity[t.name], "explained": list(t.explained)}
        for t in library.terms
    ]
    driver.execute_query("MATCH (n) DETACH DELETE n")
    for label, key in (("Passage", "id"), ("Term", "name"), ("Section", "name"), ("Page", "name")):
        driver.execute_query(
            f"CREATE CONSTRAINT {label.lower()}_key IF NOT EXISTS "
            f"FOR (n:{label}) REQUIRE n.{key} IS UNIQUE"
        )
    driver.execute_query(
        "UNWIND $rows AS r CREATE (:Term {name: r.name, rarity: r.rarity})", rows=terms
    )
    driver.execute_query(
        """
        UNWIND $rows AS r
        CREATE (p:Passage {id: r.id, spread: r.spread})
        MERGE (page:Page {name: r.page})
        MERGE (section:Section {name: r.section})
        MERGE (section)-[:IN]->(page)
        CREATE (p)-[:IN]->(section)
        WITH p, r UNWIND r.holds AS name
        MATCH (t:Term {name: name}) CREATE (p)-[:MENTIONS]->(t)
        """,
        rows=passages,
    )
    driver.execute_query(
        """
        UNWIND $rows AS r
        MATCH (a:Passage {id: r.a}), (b:Passage {id: r.b}) CREATE (a)-[:NEXT]->(b)
        """,
        rows=beside,
    )
    driver.execute_query(
        """
        UNWIND $rows AS r UNWIND r.explained AS id
        MATCH (p:Passage {id: id}), (t:Term {name: r.name}) CREATE (p)-[:EXPLAINS]->(t)
        """,
        rows=terms,
    )
    driver.execute_query(
        """
        UNWIND $rows AS r
        MATCH (a:Term {name: r.start}), (b:Term {name: r.end})
        CREATE (a)-[:LINKED {how: r.how, passage: r.passage}]->(b)
        """,
        rows=[vars(link) for link in links],
    )
    counts, _, _ = driver.execute_query(
        """
        MATCH (n) WITH count(n) AS nodes
        MATCH ()-[r]->() RETURN nodes, count(r) AS links
        """
    )
    return dict(counts[0])


# Every branch takes at most two steps from a term of the question or from a close passage.
WALK = """
CALL () {
    UNWIND $terms AS name
    MATCH (t:Term {name: name})<-[:EXPLAINS]-(p:Passage)
    RETURN p, 'explains a term of the question' AS way, t.rarity AS value
  UNION ALL
    UNWIND $terms AS name
    MATCH (t:Term {name: name})-[l:LINKED]-(u:Term), (p:Passage {id: l.passage})
    RETURN p, 'says how a term of the question is linked' AS way,
           t.rarity * CASE WHEN u.name IN $terms THEN 1.0 ELSE 0.5 END AS value
  UNION ALL
    UNWIND $terms AS name
    MATCH (t:Term {name: name})-[:LINKED]-(u:Term)<-[:EXPLAINS]-(p:Passage)
    WHERE NOT u.name IN $terms
    RETURN p, 'explains a linked term' AS way, t.rarity * u.rarity AS value
  UNION ALL
    UNWIND $starts AS s
    MATCH (a:Passage {id: s.passage})-[:MENTIONS]->(t:Term)<-[:EXPLAINS]-(p:Passage)
    WHERE p <> a
    RETURN p, 'explains a term of a close passage' AS way,
           s.weight * a.spread * t.rarity AS value
  UNION ALL
    UNWIND $starts AS s
    MATCH (a:Passage {id: s.passage})-[:EXPLAINS]->(t:Term)<-[:MENTIONS]-(p:Passage)
    WHERE p <> a
    RETURN p, 'mentions what a close passage explains' AS way, s.weight * t.rarity AS value
  UNION ALL
    UNWIND $starts AS s
    MATCH (a:Passage {id: s.passage})-[:NEXT]-(p:Passage)
    RETURN p, 'is beside a close passage' AS way, s.weight AS value
  UNION ALL
    UNWIND $starts AS s
    MATCH (a:Passage {id: s.passage})-[:IN]->(:Section)<-[:IN]-(p:Passage)
    RETURN p, 'is in the section of a close passage' AS way, s.weight AS value
}
RETURN p.id AS passage, way, max(value) AS value
ORDER BY passage, way
"""


def walk(driver: Driver, terms: list[str], starts: list[dict]) -> list[dict]:
    """The passages that are linked to the question, and how: {passage, way, value}."""
    rows, _, _ = driver.execute_query(WALK, terms=terms, starts=starts, routing_="r")
    return [dict(row) for row in rows]
