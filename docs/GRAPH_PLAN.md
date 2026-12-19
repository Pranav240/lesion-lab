# Neo4j against plain search plan, version 1

Status: DRAFT, waiting for Pranav's approval

Drafted on 19 December 2026, before any locked test question of the assistant had been opened, so its results did not
shape this plan. Once approved, it is tagged `graph-plan-v1` and nothing in it changes without a new version.

**Research prototype, not medical advice.**

## 1. Question

The assistant gives its model the five passages closest to the question. On the practice questions this misses a needed
passage in 5 of 20. Does a graph in Neo4j, which knows how passages are linked, find them more often?

A graph should help most when the question does not name everything it needs. For example: "How does the treatment that
uses a virus work, and for which stage is it used?" The second passage is reached through the first one.

## 2. What is compared

| Search | How it picks five passages |
|---|---|
| **Plain** | The five closest passages. The same as in the assistant today |
| **Words** | Closeness, plus a bonus for passages that contain the terms in the question. No graph |
| **Graph** | Starts from the closest passages and the question's terms, then follows links in Neo4j for at most two steps |

Each one keeps its five best. **"Words" is there to keep the comparison fair.** The graph also uses terms. If simple word matching does as well as the
graph, the links add nothing and a graph database is not needed.

Everything else is the same: the 164 passages, `nomic-embed-text` for closeness, five passages, `llama3.2:3b`, its prompt and
the safety rules.

## 3. The graph

- **Passages**, linked to their page, their section and the next passage.
- **Terms**, such as "melanoma", "stage III", "immunotherapy" or "cross-validation", each with its other names. A passage is
  linked to every term it mentions, and separately to the terms it explains.
- **Links between terms**, such as "is a treatment for", "raises the risk of", "is a sign of" or "is a test for". Each one
  names the passage that says so.

The list of terms and links is drafted with an AI coding assistant and kept as a plain file in the repo. A test checks
that the named passage really contains both terms. No model builds the graph, so building it again gives the same graph.

## 4. Questions

| Type | Practice | Test |
|---|---|---|
| Answer is in one passage | 10, already written | 40 |
| Asks for two things and names both | 10, already written | 40 |
| **Chain:** the second passage is reached through the first | 10 new | 40 |
| **Total** | **30** | **120** |

- All 120 test questions are new. The assistant's own test questions are not used again.
- The search settings are chosen on the practice questions only and then frozen.
- **The test questions are written after the graph is frozen,** so the graph cannot be built around them. The first passage of
  every question is drawn by lot with a fixed seed, so easy spots cannot be picked.
- Keys are checked by code, as before: every fact is in its passage, and no single passage answers a question that needs two.
- Pranav can read and change them before they are locked. How many he read and changed is written down.

## 5. Measures

**Primary:** the share of the 80 questions that need two passages where **every needed passage is among the five**. This is
what search is for, and no model's wording can blur it.

**Secondary:**
- The same share for each type, and for the 40 one-passage questions
- Questions the small model answers right, scored as in the assistant's plan
- Time per search, memory used, and the amount of extra code

## 6. Rules

The gap is graph minus plain on the primary measure, with a 95% interval from 5,000 paired resamples of questions, within
each type. **Neo4j earns its place only if all four are true:**

1. The gap is at least +10 points and its interval is above zero.
2. The graph is at least 5 points ahead of "words".
3. It loses no more than 2 of the 40 one-passage questions compared with plain search.
4. The small model gives at least as many right answers with it, over all 120 questions.

| Result | What happens |
|---|---|
| All four are true | The graph becomes the assistant's search, after the refusal questions are run again with it |
| "Words" does as well | The simple word bonus is noted as the better next step. Neo4j is not used |
| Anything else | Plain search stays. Neo4j is reported as a comparison that it lost |

**The result is published either way.** If Neo4j loses, the README and the resume say that it was tested and not needed.

## 7. Where it runs and what it costs

Neo4j 5.26 Community, the long-term version, in a container on GitHub's own machines, next to the local model. All three
searches and all answers run there, so they are comparable. Nothing heavy runs on the laptop and no sign-in is needed.

**Cost: ₹0.** No Azure and no paid service.

## 8. Limits

- 164 passages are very few. This says nothing about large collections, which is where graph databases are normally used.
- A collection this small fits in memory, so the same links could be kept in a Python dictionary. The test can show that
  **links** help. It cannot show that a **database** is needed at this size, and the README will say so.
- The same AI tool drafts the graph and the questions. Drawing the passages by lot and writing the questions after the freeze
  reduce this problem but do not remove it.
- 80 questions give an interval about 11 points wide on each side, so only a clear gain can pass.

## 9. Order of work

1. Approval and tag.
2. Write the terms and links, the graph search, the "words" search and their tests.
3. Choose the settings on the 30 practice questions, then freeze.
4. Write the 120 test questions and lock them.
5. Run the test once, on GitHub. Report it, whatever it shows.
