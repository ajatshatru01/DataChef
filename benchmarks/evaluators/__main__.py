"""Print one summary per adapter and scripted responder."""

import argparse
import json
from collections import defaultdict
from collections.abc import Callable

from ..adapters import Adapter, Agent
from ..adapters.control import PolarsControl
from ..adapters.datachef import DataChefAdapter
from ..generators.development import BASE, DRAFTS, VARIANTS, Scenario, generate, scenarios
from ..replay import investigate
from .controls import responders
from .scoring import Score, score, summary


def run(factory: Callable[[], Adapter], pack: list[Scenario], seed: int) -> dict:
    adapter = factory()
    groups: dict[str, list[Score]] = defaultdict(list)
    by_variant: dict[str, dict[str, list[Score]]] = defaultdict(lambda: defaultdict(list))
    unsupported = []
    for scenario in pack:
        cases = generate(seed, scenario)
        for i in range(0, len(cases), 3):
            family = cases[i : i + 3]
            agents = responders(family[0], adapter)
            if not agents:
                unsupported.append(family[0].family_id)
            for label, agent in agents.items():
                for case in family:

                    def policy(selected: Agent = agent) -> Agent:
                        return selected

                    trace = investigate(case, factory, policy)
                    result = score(case, trace, factory, family=family)
                    groups[label].append(result)
                    by_variant[label][case.variant].append(result)
    return {
        "adapter": adapter.version,
        "seed": seed,
        "unsupported": unsupported,
        "by_variant": {
            label: {variant: summary(rows[variant]) for variant in VARIANTS}
            for label, rows in by_variant.items()
        },
        "controls": {name: summary(scores) for name, scores in groups.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--drafts", action="store_true")
    args = parser.parse_args()
    pack = scenarios(DRAFTS) if args.drafts else [BASE]
    for factory in (DataChefAdapter, PolarsControl):
        print(json.dumps(run(factory, pack, args.seed), allow_nan=False))
