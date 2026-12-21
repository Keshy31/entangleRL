"""
Throughput benchmark: environment steps/s with random actions, and with the
policy network in the loop, across topologies and batch sizes. Run this
first on any new GPU to size num_envs.

Usage:
    python -m src.stabilizer.bench
    python -m src.stabilizer.bench --topologies line5 h7 line8 --num_envs 4096 16384 65536
"""
import argparse
import time

import torch

from src.stabilizer.env import SynthesisEnv
from src.stabilizer.policy import ActorCritic, sample_actions


def _sync(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()


@torch.no_grad()
def bench(topology, num_envs, device, steps=200, hidden=512, layers=3):
    t0 = time.time()
    env = SynthesisEnv(topology, num_envs=num_envs, device=device, seed=0)
    obs = env.reset()
    _sync(device)
    t_reset = time.time() - t0

    gen = torch.Generator(device=device).manual_seed(0)
    for _ in range(10):
        a = torch.multinomial(env.action_mask().float(), 1, generator=gen).squeeze(1)
        env.step(a)
    _sync(device)
    t0 = time.time()
    for _ in range(steps):
        a = torch.multinomial(env.action_mask().float(), 1, generator=gen).squeeze(1)
        env.step(a)
    _sync(device)
    env_sps = steps * num_envs / (time.time() - t0)

    net = ActorCritic(env.obs_dim, env.num_actions, hidden, layers).to(device)
    obs = env.o_obs
    _sync(device)
    t0 = time.time()
    for _ in range(steps):
        mask = env.action_mask()
        logits, _ = net(obs, mask)
        a, _ = sample_actions(logits, gen)
        obs, _, _, _ = env.step(a)
    _sync(device)
    policy_sps = steps * num_envs / (time.time() - t0)
    mem = torch.cuda.max_memory_allocated() / 2 ** 30 if device.startswith("cuda") else 0.0
    return {"topology": topology, "n": env.n, "actions": env.num_actions, "num_envs": num_envs,
            "reset_s": t_reset, "env_sps": env_sps, "policy_sps": policy_sps, "peak_gib": mem}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--topologies", nargs="+", default=["line4", "line5", "h7", "line8"])
    p.add_argument("--num_envs", nargs="+", type=int, default=[1024, 4096, 16384])
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.device.startswith("cuda"):
        print(f"GPU: {torch.cuda.get_device_name()}  torch {torch.__version__}")
    print(f"{'topology':>9} {'n':>3} {'A':>4} {'envs':>7} {'reset s':>8} "
          f"{'env SPS':>12} {'policy SPS':>12} {'peak GiB':>9}")
    for topo_name in args.topologies:
        for b in args.num_envs:
            if args.device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            r = bench(topo_name, b, args.device, args.steps)
            print(f"{r['topology']:>9} {r['n']:>3} {r['actions']:>4} {r['num_envs']:>7} "
                  f"{r['reset_s']:>8.1f} {r['env_sps']:>12,.0f} {r['policy_sps']:>12,.0f} "
                  f"{r['peak_gib']:>9.2f}", flush=True)


if __name__ == "__main__":
    main()
