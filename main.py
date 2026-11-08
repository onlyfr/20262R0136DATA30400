"""DATA304 final project: which product are these reviews about?

    python main.py <stage>

Each commit adds one stage to STAGES.
"""
import argparse
import random

import numpy as np

from src.common import SEED, load_data, log


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def stage_data(args):
    """Sanity check of the data pipeline."""
    d = load_data()
    log(f"catalog {len(d['docs'])} | train {len(d['tr_rev'])} (fit {len(d['fit'])}, val {len(d['val'])}) | test {len(d['te_rev'])}")
    log("example review:", d["tr_rev"][0][0][:200])
    log("example item  :", d["docs"][d["tr_gold"][0]][:200])


STAGES = {"data": stage_data}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=STAGES)
    args = p.parse_args()
    seed_everything()
    STAGES[args.stage](args)


if __name__ == "__main__":
    main()
