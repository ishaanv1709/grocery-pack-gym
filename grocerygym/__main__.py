import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean

from .physics import PackingGym, defects, fixture
from .policies import first_fit, strong_base, train


def run(case, policy, capture=False):
    env = PackingGym()
    obs = env.reset(case)
    actions = []
    done = False
    while not done:
        action = policy(obs)
        obs, reward, done, _ = env.step(action)
        if capture:
            actions.append(dict(action=type(action).__name__, **asdict(action), reward=round(reward, 3)))
    return env.score(), actions, [asdict(item) for item in env.stack]


def report():
    setup = [("first_fit", None, first_fit), ("constraint_greedy", None, strong_base)]
    setup.extend(("tabular_rl", seed, train(seed)) for seed in (17, 29, 43))
    raw = []
    for shift, start, suite in ((False, 10000, "held_out"), (True, 20000, "heavier_order")):
        for seed in range(start, start+160):
            for name, training_seed, policy in setup:
                score, _, _ = run(fixture(seed, shift=shift), policy)
                raw.append(dict(suite=suite, seed=seed, policy=name, training_seed=training_seed, **score,
                                defects=defects(score["carry"])))
    summary = []
    for suite in ("held_out", "heavier_order"):
        for policy in ("first_fit", "constraint_greedy", "tabular_rl"):
            rows = [row for row in raw if (row["suite"], row["policy"]) == (suite, policy)]
            summary.append(dict(suite=suite, policy=policy, episodes=len(rows),
                                **{key: round(mean(row[key] for row in rows),4)
                                   for key in ("success","missing","defects","turns")}))
    return {"training_seeds": [17,29,43], "fixtures_per_suite": 160, "summary": summary, "records": raw}


def main():
    parser = argparse.ArgumentParser(description="Run a packing replay or matched benchmark")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--first-fit", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.benchmark:
        data = report()
        print(json.dumps(data["summary"], indent=2))
    else:
        case = fixture(args.seed)
        score, actions, placed = run(case, first_fit if args.first_fit else strong_base, capture=True)
        data = {"fixture": asdict(case), "actions": actions, "placed": placed, "score": score}
        print(json.dumps(data, indent=2))
    if args.out:
        args.out.write_text(json.dumps(data, indent=2)+chr(10),encoding="utf-8")


if __name__ == "__main__":
    main()
