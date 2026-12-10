"""Command line interface for training, resuming, evaluating and comparing."""
import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

from .core import ShopParams, InventoryEnv, legal_mask, run_value_iteration, compare_strategies
from .learners import bellman_backup, epsilon_greedy, q_update

GAMMA = 0.95
VERSION = 1

def _positive_int(x):
    v = int(x)
    if v < 1: raise argparse.ArgumentTypeError("must be >= 1")
    return v

def _nonnegative_int(x):
    v = int(x)
    if v < 0: raise argparse.ArgumentTypeError("must be >= 0")
    return v

def _alpha(x):
    v = float(x)
    if not 0 < v <= 1: raise argparse.ArgumentTypeError("must be in (0, 1]")
    return v

def _half_life(x):
    v = float(x)
    if not (v > 0): raise argparse.ArgumentTypeError("must be > 0")
    return v

def _epsilon(x):
    v = float(x)
    if not 0 <= v <= 1: raise argparse.ArgumentTypeError("must be in [0, 1]")
    return v

def _json_safe(obj):
    if isinstance(obj, dict): return {k: _json_safe(v) for k,v in obj.items()}
    if isinstance(obj, (list, tuple)): return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray): return _json_safe(obj.tolist())
    if isinstance(obj, np.integer): return int(obj)
    if isinstance(obj, np.floating): return float(obj)
    return obj

def _atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(_json_safe(data), f, allow_nan=False)
            f.write("\n")
        os.replace(tmp, path)
    except Exception:
        try: os.unlink(tmp)
        except OSError: pass
        raise

def _load_checkpoint(path):
    try:
        with open(path, encoding="utf-8") as f: d = json.load(f)
        if d.get("version") != VERSION: raise ValueError("unsupported checkpoint version")
        required = {"fee","seed","alpha","half_life","epsilon","days_trained","q","visits","env_state","agent_rng"}
        if not required.issubset(d): raise ValueError("checkpoint is missing required fields")
        return d
    except (OSError, json.JSONDecodeError, TypeError) as e:
        raise ValueError(f"cannot read checkpoint: {e}") from None

def _restore_array(rows, name):
    a = np.array([[(-np.inf if x is None else float(x)) for x in row] for row in rows], dtype=float)
    if a.shape != (11,11): raise ValueError(f"invalid {name} shape")
    return a

def train(args):
    if args.resume:
        d = _load_checkpoint(args.resume)
        if d["fee"] != args.fee or d["seed"] != args.seed:
            raise ValueError("resume fee/seed does not match checkpoint")
        alpha = d["alpha"] if args.alpha is None else args.alpha
        half = (float("inf") if d["half_life"] == "inf" else float(d["half_life"])) if args.half_life is None else args.half_life
        eps = d["epsilon"] if args.epsilon is None else args.epsilon
        if alpha != d["alpha"] or half != (float("inf") if d["half_life"] == "inf" else float(d["half_life"])) or eps != d["epsilon"]:
            raise ValueError("resume learning settings do not match checkpoint")
        q = _restore_array(d["q"], "q")
        visits = np.asarray(d["visits"], dtype=float)
        if visits.shape != (11,11): raise ValueError("invalid visits shape")
        env = InventoryEnv(ShopParams(order_fixed_cost=args.fee))
        env.set_state(d["env_state"])
        agent_rng = np.random.default_rng()
        agent_rng.bit_generator.state = d["agent_rng"]
        total = int(d["days_trained"])
    else:
        alpha = args.alpha if args.alpha is not None else 0.5
        half = args.half_life if args.half_life is not None else 50.0
        eps = args.epsilon if args.epsilon is not None else 0.2
        params = ShopParams(order_fixed_cost=args.fee)
        mask = legal_mask(params)
        q = np.zeros(mask.shape); q[~mask] = -np.inf
        visits = np.zeros(mask.shape)
        env_seed, agent_seed = np.random.SeedSequence(args.seed).spawn(2)
        env = InventoryEnv(params)
        state, _ = env.reset(seed=env_seed)
        agent_rng = np.random.default_rng(agent_seed)
        total = 0
    params = ShopParams(order_fixed_cost=args.fee)
    mask = legal_mask(params)
    # Recover current observation from the saved environment.
    state = env.get_state()["stock"]
    if state is None:
        state, _ = env.reset()
    for _ in range(args.days):
        action = epsilon_greedy(q, state, eps, mask, agent_rng)
        next_state, reward, terminated, truncated, _ = env.step(action)
        step_alpha = alpha / (1.0 + visits[state, action] / half)
        visits[state, action] += 1
        q_update(q, state, action, reward, next_state, step_alpha, GAMMA, mask)
        state = next_state
        if terminated or truncated:
            state, _ = env.reset()
    total += args.days
    q_rows = [[None if not mask[s,a] else float(q[s,a]) for a in range(11)] for s in range(11)]
    data = {
        "version": VERSION, "fee": args.fee, "seed": args.seed,
        "alpha": alpha, "half_life": ("inf" if math.isinf(half) else half), "epsilon": eps,
        "days_trained": total, "q": q_rows, "visits": visits.tolist(),
        "env_state": env.get_state(), "agent_rng": agent_rng.bit_generator.state,
    }
    _atomic_json(args.out, data)
    print(json.dumps({"status":"saved","days_trained":total,"out":str(args.out)}, separators=(",",":")))

def evaluate(path):
    d = _load_checkpoint(path)
    q = _restore_array(d["q"], "q")
    params = ShopParams(order_fixed_cost=int(d["fee"]))
    mask = legal_mask(params)
    if q.shape != mask.shape: raise ValueError("invalid Q table")
    policy = np.where(mask, q, -np.inf).argmax(axis=1).astype(int).tolist()
    from .core import greedy_policy, score_policy
    pol = greedy_policy(q, mask, "Q-learning")
    score = score_policy(params, pol, GAMMA)
    optimum = run_value_iteration(params, GAMMA, bellman_backup).score
    digest = hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()
    out = {"days_trained":int(d["days_trained"]),"fee":int(d["fee"]),"seed":int(d["seed"]),
           "score":float(score),"optimum":float(optimum),"regret":float(optimum-score),
           "policy":policy,"q_sha256":digest}
    print(json.dumps(out, separators=(",",":"), allow_nan=False))

def compare(args):
    params = ShopParams(order_fixed_cost=args.fee)
    result = compare_strategies(params, GAMMA, backup=bellman_backup,
        choose_action=epsilon_greedy, update=q_update, q_steps=args.days,
        seeds=tuple(range(args.n_seeds)))
    print(json.dumps({"fee":args.fee,"days":args.days,"n_seeds":args.n_seeds,
        "optimum":result.optimum,"routes":result.rows()}, separators=(",",":")))

def _at_least_two(x):
    v = int(x)
    if v < 2:
        raise argparse.ArgumentTypeError('must be >= 2')
    return v

def build_parser():
    p=argparse.ArgumentParser(prog="python -m shoplearn")
    sub=p.add_subparsers(dest="command",required=True)
    t=sub.add_parser("train")
    t.add_argument("--fee",type=_nonnegative_int,required=True)
    t.add_argument("--days",type=_positive_int,required=True)
    t.add_argument("--seed",type=_nonnegative_int,required=True)
    t.add_argument("--out",required=True)
    t.add_argument("--resume")
    t.add_argument("--alpha",type=_alpha)
    t.add_argument("--half-life",type=_half_life)
    t.add_argument("--epsilon",type=_epsilon)
    e=sub.add_parser("evaluate"); e.add_argument("file")
    c=sub.add_parser("compare")
    c.add_argument("--fee",type=_nonnegative_int,required=True)
    c.add_argument("--days",type=_positive_int,required=True)
    c.add_argument("--n-seeds",type=_at_least_two,required=True)
    return p

def main():
    parser=build_parser()
    try:
        args=parser.parse_args()
        if args.command=="train": train(args)
        elif args.command=="evaluate": evaluate(args.file)
        elif args.command=="compare": compare(args)
    except (ValueError, OSError, KeyError, TypeError, OverflowError) as e:
        print(f"error: {e}",file=sys.stderr)
        raise SystemExit(2)

if __name__=="__main__": main()
