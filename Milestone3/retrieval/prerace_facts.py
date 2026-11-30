"""
Milestone 3 - Task D: pre-race graph facts for the podium explanation.

Seven parameterised Cypher templates that describe one driver going into one race, built ONLY from races
strictly before the scored race's date (`r.date < scored.date`), so the explanation can never see the answer.

    from prerace_facts import prerace_facts
    facts = prerace_facts(session, race_id=1065, driver_id=830, constructor_id=9)
    facts["prompt_block"]    # paste into Member 3's explanation prompt
    facts["sentences"]       # the same facts as a list of plain sentences
    facts["queries"]         # [{template, cypher, params, rows}] for the "Cypher used" panel
    facts["facts"]           # raw rows per template (None = no earlier data in the graph)

Leakage rules
  * every history template compares Race.date with the scored race's date, strictly "<"
  * the scored race's own Result is only read for `grid` and the constructor (both known before the start), never
    for position / points / status; its Qualifying node is read for the qualifying position and times
  * every history template returns `latest_race_used`; prerace_facts() raises LeakageError if it is >= the cutoff
  * windows match the model's features (last 10 races for drivers and teams, last 8 races at the circuit), so the facts and the
    SHAP contributions talk about the same things

Other rules from Task A are kept: $parameters only, named columns, ends with an aggregation or LIMIT, Milestone 2
relationship directions. Reuses the DRIVER / FINISHED / NON_MECHANICAL snippets from cypher_templates.py.

Usage
  python prerace_facts.py                    # Verstappen, 2021 Italian GP, plus the "first race ever" and leakage checks
  python prerace_facts.py RACE_ID DRIVER_ID  # one entry
"""
import sys

from cypher_templates import DRIVER, FINISHED, NON_MECHANICAL

DEFAULTS = {"constructorId": None, "nRaces": 10, "teamRaces": 10, "circuitRaces": 8}

P = {}


class LeakageError(AssertionError):
    pass


def add(name, entities, question, cypher, example):
    P[name] = {"name": f"prerace.{name}", "entities": entities, "question": question,
               "cypher": cypher.strip(), "example": example}


# ---------------------------------------------------------------- 0. the entry itself (known before the start)
add("entry_start", ["race", "driver"],
    "Where does this driver start the scored race, and for which team?",
    f"""
MATCH (scored:Race {{raceId: $raceId}})-[:AT_CIRCUIT]->(ci:Circuit), (scored)-[:IN_SEASON]->(s:Season),
      (d:Driver {{driverId: $driverId}})
OPTIONAL MATCH (res:Result)-[:FOR_RACE]->(scored), (res)-[:BY_DRIVER]->(d), (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
OPTIONAL MATCH (q:Qualifying)-[:FOR_RACE]->(scored), (q)-[:BY_DRIVER]->(d)
RETURN scored.name AS race, s.year AS season, scored.round AS round, toString(scored.date) AS race_date,
       ci.circuitId AS circuit_id, ci.circuit_name AS circuit, {DRIVER} AS driver,
       c.constructorId AS constructor_id, c.constructor_name AS constructor,
       res.grid AS grid, q.position AS quali_position, q.q1 AS q1, q.q2 AS q2, q.q3 AS q3
LIMIT 1
""", {"raceId": 1065, "driverId": 830})

# ---------------------------------------------------------------- 1. driver at this circuit
add("driver_circuit_record", ["race", "driver"],
    "What was the driver's record at this circuit before this race?",
    f"""
MATCH (scored:Race {{raceId: $raceId}})-[:AT_CIRCUIT]->(ci:Circuit)
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(ci)
WHERE r.date < scored.date
RETURN {DRIVER} AS driver, ci.circuit_name AS circuit, toString(scored.date) AS cutoff_date,
       count(res) AS prior_starts,
       sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS wins,
       sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS podiums,
       min(res.position) AS best_finish,
       round(avg(res.position), 2) AS avg_classified_finish,
       toString(max(r.date)) AS latest_race_used
""", {"raceId": 1073, "driverId": 830})

# ---------------------------------------------------------------- 2. driver form (last n races)
add("driver_recent_form", ["race", "driver"],
    "How has the driver finished in the last 10 races before this one?",
    f"""
MATCH (scored:Race {{raceId: $raceId}})
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)
WHERE r.date < scored.date
WITH scored, d, res, r
ORDER BY r.date DESC
LIMIT $nRaces
RETURN {DRIVER} AS driver, toString(scored.date) AS cutoff_date, count(res) AS races_considered,
       sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS podiums,
       sum(CASE WHEN res.position IS NULL THEN 1 ELSE 0 END) AS not_classified,
       round(avg(res.positionOrder), 2) AS avg_finish_order,
       collect(toString(r.year) + ' ' + r.name + ': ' + coalesce('P' + toString(res.position), 'not classified')) AS last_races,
       toString(max(r.date)) AS latest_race_used
""", {"raceId": 1073, "driverId": 830})

# ---------------------------------------------------------------- 3. driver's season so far + points rank
add("driver_season_so_far", ["race", "driver"],
    "How many points does the driver have this season before this race, and what is his rank?",
    """
MATCH (scored:Race {raceId: $raceId})-[:IN_SEASON]->(s:Season)
MATCH (res:Result)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s), (res)-[:BY_DRIVER]->(d:Driver)
WHERE r.date < scored.date
WITH scored, s, d, sum(res.points) AS points, count(res) AS races,
     sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS wins,
     sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS podiums, max(r.date) AS latest
ORDER BY points DESC, wins DESC
WITH scored, s, size(collect(d)) AS drivers_scored,
     collect({driverId: d.driverId, driver: d.forename + ' ' + d.surname, points: points, races: races,
              wins: wins, podiums: podiums, latest: latest}) AS standings
UNWIND range(0, drivers_scored - 1) AS i
WITH scored, s, drivers_scored, standings[i] AS row, i + 1 AS points_rank
WHERE row.driverId = $driverId
RETURN row.driver AS driver, s.year AS season, toString(scored.date) AS cutoff_date,
       row.races AS races_so_far, row.points AS points, row.wins AS wins, row.podiums AS podiums,
       points_rank, drivers_scored, toString(row.latest) AS latest_race_used
LIMIT 1
""", {"raceId": 1073, "driverId": 830})

# ---------------------------------------------------------------- 4. constructor reliability (last n races)
add("constructor_reliability", ["race", "constructor"],
    "How reliable has the team been in its last 10 races before this one?",
    f"""
MATCH (scored:Race {{raceId: $raceId}})
MATCH (c:Constructor {{constructorId: $constructorId}})<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(r:Race)
WHERE r.date < scored.date
WITH scored, c, r, collect(res) AS entries
ORDER BY r.date DESC
LIMIT $teamRaces
UNWIND entries AS res
MATCH (res)-[:HAS_STATUS]->(st:Status)
WITH scored, c, r, st, {FINISHED} AS finished
RETURN c.constructor_name AS constructor, toString(scored.date) AS cutoff_date,
       count(DISTINCT r) AS races_considered, count(*) AS entries,
       sum(CASE WHEN finished THEN 1 ELSE 0 END) AS classified_finishes,
       sum(CASE WHEN NOT finished THEN 1 ELSE 0 END) AS retirements,
       sum(CASE WHEN NOT finished AND NOT st.status IN {NON_MECHANICAL} THEN 1 ELSE 0 END) AS mechanical_retirements,
       round(100.0 * sum(CASE WHEN finished THEN 1 ELSE 0 END) / count(*), 1) AS finish_rate_pct,
       toString(max(r.date)) AS latest_race_used
""", {"raceId": 1073, "constructorId": 9})

# ---------------------------------------------------------------- 5. constructor form (last n races)
add("constructor_recent_form", ["race", "constructor"],
    "How well has the team scored in its last 10 races before this one?",
    """
MATCH (scored:Race {raceId: $raceId})
MATCH (c:Constructor {constructorId: $constructorId})<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(r:Race)
WHERE r.date < scored.date
WITH scored, c, r, collect(res) AS entries
ORDER BY r.date DESC
LIMIT $teamRaces
UNWIND entries AS res
RETURN c.constructor_name AS constructor, toString(scored.date) AS cutoff_date,
       count(DISTINCT r) AS races_considered, sum(res.points) AS points,
       sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS podium_finishes,
       round(avg(res.positionOrder), 2) AS avg_finish_order,
       toString(max(r.date)) AS latest_race_used
""", {"raceId": 1073, "constructorId": 9})

# ---------------------------------------------------------------- 6. front-row conversion at this circuit
add("circuit_front_row_conversion", ["race"],
    "At this circuit, how often did a front-row starter finish on the podium (last 8 races)?",
    """
MATCH (scored:Race {raceId: $raceId})-[:AT_CIRCUIT]->(ci:Circuit)
MATCH (r:Race)-[:AT_CIRCUIT]->(ci)
WHERE r.date < scored.date
WITH scored, ci, r
ORDER BY r.date DESC
LIMIT $circuitRaces
MATCH (res:Result)-[:FOR_RACE]->(r)
WHERE res.grid IN [1, 2]
RETURN ci.circuit_name AS circuit, toString(scored.date) AS cutoff_date,
       count(DISTINCT r) AS races_considered, count(res) AS front_row_starts,
       sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS front_row_podiums,
       round(100.0 * sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) / count(res), 1) AS podium_rate_pct,
       toString(max(r.date)) AS latest_race_used
""", {"raceId": 1073})

PRERACE_TEMPLATES = P


# ---------------------------------------------------------------- running them
def _run(session, key, params, log):
    full = {**DEFAULTS, **params}
    rows = [dict(r) for r in session.run(P[key]["cypher"], full)]
    log.append({"template": P[key]["name"], "cypher": P[key]["cypher"], "params": full, "rows": rows})
    return rows


def check_no_leak(queries, cutoff):
    """ISO dates compare correctly as strings. Any history row that touches the cutoff day or later is a bug."""
    for q in queries:
        for row in q["rows"]:
            used = row.get("latest_race_used")
            if used is not None and used >= cutoff:
                raise LeakageError(f"{q['template']} used a race on {used}, not before {cutoff}")


def _p(v, prefix="P"):
    return "n/a" if v is None else f"{prefix}{v}"


def _plural(n, word):
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def sentences_from(facts, cutoff):
    """One plain sentence per fact. Missing history is stated explicitly so the LLM never fills the gap."""
    e = facts["entry"]
    who, circuit, race = e.get("driver"), e.get("circuit"), f"{e.get('season')} {e.get('race')}"
    out = []

    start = []
    if e.get("grid") is not None:
        start.append("starts from the pit lane" if e["grid"] == 0 else f"starts from grid position P{e['grid']}")
    if e.get("quali_position") is not None:
        start.append(f"qualified P{e['quali_position']}")
    if start:
        out.append(f"{who} " + " and ".join(start) + f" in the {race}" +
                   (f" for {e['constructor']}." if e.get("constructor") else "."))

    r = facts["driver_circuit"]
    if r is None:
        out.append(f"{who} has no earlier starts at {circuit} in the knowledge graph.")
    else:
        out.append(f"At {circuit} before {cutoff}, {who} has {_plural(r['prior_starts'], 'start')}: "
                   f"{_plural(r['wins'], 'win')}, {_plural(r['podiums'], 'podium')}, best finish {_p(r['best_finish'])}, "
                   f"average classified finish {_p(r['avg_classified_finish'], '')}.")

    r = facts["driver_form"]
    if r is None:
        out.append(f"{who} has no earlier races in the knowledge graph.")
    else:
        out.append(f"In {who}'s last {_plural(r['races_considered'], 'race')} before {cutoff}: "
                   f"{_plural(r['podiums'], 'podium')}, average finishing order {_p(r['avg_finish_order'], '')}, "
                   f"{r['not_classified']} not classified. Results: " + "; ".join(r["last_races"]) + ".")

    r = facts["driver_season"]
    if r is None:
        out.append(f"{who} has no earlier races in the {e.get('season')} season in the knowledge graph.")
    else:
        out.append(f"Before this race {who} has {r['points']:g} points from {_plural(r['races_so_far'], 'race')} in {r['season']} "
                   f"({_plural(r['wins'], 'win')}, {_plural(r['podiums'], 'podium')}), P{r['points_rank']} of "
                   f"{r['drivers_scored']} drivers by points.")

    r = facts["constructor_reliability"]
    if r is None:
        out.append("The constructor has no earlier races in the knowledge graph.")
    else:
        out.append(f"{r['constructor']} over its last {_plural(r['races_considered'], 'race')} before {cutoff}: "
                   f"{r['classified_finishes']} classified finishes from {r['entries']} entries ({r['finish_rate_pct']}%), "
                   f"{_plural(r['retirements'], 'retirement')}, of which {r['mechanical_retirements']} mechanical.")

    r = facts["constructor_form"]
    if r is not None:
        out.append(f"{r['constructor']} scored {r['points']:g} points in its last {_plural(r['races_considered'], 'race')} "
                   f"before {cutoff}, with {_plural(r['podium_finishes'], 'podium finish').replace('finishs', 'finishes')} and an average finishing order of "
                   f"{_p(r['avg_finish_order'], '')} across its cars.")

    r = facts["circuit_front_row"]
    if r is None:
        out.append(f"No earlier races at {circuit} with front-row data in the knowledge graph.")
    else:
        out.append(f"At {r['circuit']}, front-row starters reached the podium in {r['front_row_podiums']} of "
                   f"{r['front_row_starts']} cases ({r['podium_rate_pct']}%) over the last {_plural(r['races_considered'], 'race')} "
                   f"before {cutoff}.")
    return out


def to_prompt_block(sentences, cutoff):
    head = (f"PRE-RACE FACTS FROM THE KNOWLEDGE GRAPH (only races before {cutoff}; the result of this race is NOT included). "
            "Use only these facts about the past; if something is not listed, say the graph has no data for it.")
    return head + "\n" + "\n".join(f"- {s}" for s in sentences)


def prerace_facts(session, race_id, driver_id, constructor_id=None, n_races=10, team_races=10, circuit_races=8):
    """All Task D facts for one driver-race. constructor_id is only needed when the entry is not stored in the graph."""
    base = {"raceId": int(race_id), "driverId": int(driver_id),
            "nRaces": n_races, "teamRaces": team_races, "circuitRaces": circuit_races}
    log = []
    entry_rows = _run(session, "entry_start", base, log)
    if not entry_rows:
        raise ValueError(f"raceId {race_id} / driverId {driver_id} not found in the graph")
    entry = entry_rows[0]
    cutoff = entry["race_date"]
    cid = constructor_id if constructor_id is not None else entry.get("constructor_id")
    if cid is None:
        raise ValueError("constructor_id is required: this driver has no stored entry in that race")
    team = {**base, "constructorId": int(cid)}

    def first(key, params):
        rows = _run(session, key, params, log)
        return rows[0] if rows else None

    facts = {"entry": entry,
             "driver_circuit": first("driver_circuit_record", base),
             "driver_form": first("driver_recent_form", base),
             "driver_season": first("driver_season_so_far", base),
             "constructor_reliability": first("constructor_reliability", team),
             "constructor_form": first("constructor_recent_form", team),
             "circuit_front_row": first("circuit_front_row_conversion", base)}
    check_no_leak(log, cutoff)
    sentences = sentences_from(facts, cutoff)
    return {"race_id": int(race_id), "driver_id": int(driver_id), "constructor_id": int(cid), "cutoff_date": cutoff,
            "facts": facts, "sentences": sentences, "prompt_block": to_prompt_block(sentences, cutoff), "queries": log}


# ---------------------------------------------------------------- command line check
def main(argv):
    from neo4j import GraphDatabase
    from Create_kg import read_config
    cfg = read_config()
    driver = GraphDatabase.driver(cfg["URI"], auth=(cfg["USERNAME"], cfg["PASSWORD"]))
    try:
        with driver.session(database=cfg.get("DATABASE") or None) as session:
            if argv:
                cases = [(int(argv[0]), int(argv[1]), None)]
            else:
                rid = session.run("MATCH (r:Race {name: 'Italian Grand Prix', year: 2021}) RETURN r.raceId AS id").single()["id"]
                cases = [(rid, 830, 9)]
            for race_id, driver_id, cid in cases:
                out = prerace_facts(session, race_id, driver_id, cid)
                print(f"\n== race {race_id}, driver {driver_id}, cutoff {out['cutoff_date']}\n{out['prompt_block']}")
            if not argv:
                first_race = session.run("MATCH (r:Race) RETURN r.raceId AS id ORDER BY r.date LIMIT 1").single()["id"]
                d = session.run("MATCH (res:Result)-[:FOR_RACE]->(:Race {raceId: $id}), (res)-[:BY_DRIVER]->(d:Driver) "
                                "RETURN d.driverId AS id LIMIT 1", id=first_race).single()["id"]
                out = prerace_facts(session, first_race, d)
                empty = [k for k, v in out["facts"].items() if k != "entry" and v is None]
                print(f"\n== earliest race in the graph: {len(empty)}/6 history facts empty (expected 6)")
                assert len(empty) == 6, empty
                print("leakage check passed: every latest_race_used is before the cutoff date")
    finally:
        driver.close()


if __name__ == "__main__":
    main(sys.argv[1:])
