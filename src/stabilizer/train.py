"""
End-to-end GPU PPO for stabilizer-state synthesis (environment, rollouts,
and updates all stay on the device -- no CPU env workers).

Usage:
    python -m src.stabilizer.train --preset line5
    python -m src.stabilizer.train --preset h7_noise --total_steps 400_000_000
    python -m src.stabilizer.train --topology ring6 --name my_run --num_envs 8192
"""
import argparse
import json
import math
import os
import time

import torch
from torch.utils.tensorboard import SummaryWriter

from src.stabilizer import tableau as tb
from src.stabilizer import topology as topo
from src.stabilizer.env import SynthesisEnv, capture_graph
from src.stabilizer.evaluate import rollout, summarize, uniform_states
from src.stabilizer.policy import ActorCritic, log_prob_entropy, sample_actions

ENV_DEFAULTS = {
    "topology": "line5",
    "max_steps": None,
    "oneq_cost": 0.01,
    "shaping": 1.0,
    "local_weight": 0.5,
    "gamma": 0.99,
    "shaping_gamma": 1.0,
    "fail_penalty": None,
    "heldout_modulus": 10,
    "noise_aware": False,
    "pool_size": None,
}

TRAIN_DEFAULTS = {
    "total_steps": 100_000_000,
    "num_envs": 8192,
    "horizon": 32,
    "epochs": 4,
    "minibatches": 8,
    "lr": 3e-4,
    "anneal_lr": True,
    "gae_lambda": 0.95,
    "clip": 0.2,
    # 0.01 rivals the 1q gate cost (0.01) and keeps the policy near-uniform
    # over no-op gates; 0.001 converges prematurely (line4 sweep).
    "ent_coef": 0.003,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    "hidden": 256,
    "layers": 3,
    # bf16 hidden layers: slower than TF32 at these widths (cast overhead), off by default.
    "amp": False,
    "curriculum_start": 4,
    "curriculum_success": 0.9,
    "curriculum_growth": 1.25,
    "eval_every": 50,
    "eval_targets": 1024,
    "checkpoint_every": 200,
    "seed": 0,
}

PRESETS = {
    # Exact-oracle regime (n <= 5): optimality gap is measurable on every state.
    "line4": {"env": {"topology": "line4"}, "train": {"total_steps": 30_000_000}},
    "line5": {"env": {"topology": "line5"}, "train": {"total_steps": 150_000_000}},
    "t5": {"env": {"topology": "t5"}, "train": {"total_steps": 150_000_000}},
    "full5": {"env": {"topology": "full5"}, "train": {"total_steps": 150_000_000}},
    # Beyond exhaustive search: compared against Qiskit.
    "line6": {"env": {"topology": "line6"},
              "train": {"total_steps": 300_000_000, "hidden": 512}},
    "grid2x3": {"env": {"topology": "grid2x3"},
                "train": {"total_steps": 300_000_000, "hidden": 512}},
    "h7": {"env": {"topology": "h7"}, "train": {"total_steps": 500_000_000, "hidden": 512}},
    "line8": {"env": {"topology": "line8"},
              "train": {"total_steps": 1_000_000_000, "num_envs": 16384, "hidden": 1024}},
    # Noise-aware: per-episode calibration in the observation, -log(1-e) costs.
    "t5_noise": {"env": {"topology": "t5", "noise_aware": True},
                 "train": {"total_steps": 200_000_000}},
    "full5_noise": {"env": {"topology": "full5", "noise_aware": True},
                    "train": {"total_steps": 200_000_000}},
    "ring6_noise": {"env": {"topology": "ring6", "noise_aware": True},
                    "train": {"total_steps": 300_000_000, "hidden": 512}},
    "grid2x3_noise": {"env": {"topology": "grid2x3", "noise_aware": True},
                      "train": {"total_steps": 300_000_000, "hidden": 512}},
    "h7_noise": {"env": {"topology": "h7", "noise_aware": True},
                 "train": {"total_steps": 500_000_000, "hidden": 512}},
}


def build_config(args):
    env_cfg, train_cfg = dict(ENV_DEFAULTS), dict(TRAIN_DEFAULTS)
    name = args.name
    if args.preset:
        p = PRESETS[args.preset]
        env_cfg.update(p.get("env", {}))
        train_cfg.update(p.get("train", {}))
        name = name or args.preset
    for k in env_cfg:
        v = getattr(args, k, None)
        if v is not None:
            env_cfg[k] = v
    for k in train_cfg:
        v = getattr(args, k, None)
        if v is not None:
            train_cfg[k] = v
    name = name or env_cfg["topology"]
    return name, env_cfg, train_cfg


def make_eval_set(env_cfg, count, device, seed=12345):
    n, _ = topo.get(env_cfg["topology"])
    X, Z, R = uniform_states(n, count, seed=seed, heldout_modulus=env_cfg["heldout_modulus"])
    optimum = None
    if n <= 5:
        from src.stabilizer.oracle import load_or_build, lookup
        keys, costs = load_or_build(env_cfg["topology"], device=device)
        optimum = lookup(keys, costs, tb.exact_keys(X, Z, R).to(device)).cpu()
    calib = None
    if env_cfg["noise_aware"]:
        probe = SynthesisEnv(**env_cfg, num_envs=count, device=device, seed=seed)
        probe._sample_calibration(torch.arange(count, device=device))
        calib = (probe.e1.clone(), probe.e2.clone())
    return X, Z, R, optimum, calib


def _sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


class Rollout:
    """T policy + environment steps written straight into the PPO buffers.

    On CUDA the whole horizon is captured as one CUDA graph and replayed each
    update (policy weights are updated in place by the optimizer, so the graph
    always sees the current policy). Random numbers -- Gumbel noise for action
    sampling, reset-pool picks, calibrations -- are drawn into buffers before
    each replay.
    """

    def __init__(self, env, net, horizon, seed=0):
        T, B, A, D = horizon, env.num_envs, env.num_actions, env.obs_dim
        dev = env.device
        self.env, self.net, self.T = env, net, T
        self.gen = torch.Generator(device=dev).manual_seed(seed)
        self.obs = torch.zeros(T, B, D, device=dev)
        self.mask = torch.zeros(T, B, A, dtype=torch.bool, device=dev)
        self.act = torch.zeros(T, B, dtype=torch.long, device=dev)
        self.logp = torch.zeros(T, B, device=dev)
        self.rew = torch.zeros(T, B, device=dev)
        self.done = torch.zeros(T, B, device=dev)
        self.val = torch.zeros(T, B, device=dev)
        self.next_val = torch.zeros(B, device=dev)
        self.stats = torch.zeros(5, device=dev)    # episodes, successes, cx, length, cost
        self.u = torch.zeros(T, B, A, device=dev)
        self.pick = torch.zeros(T, B, dtype=torch.long, device=dev)
        self.u1 = torch.zeros(T, B, env.n, device=dev) if env.noise_aware else None
        self.u2 = torch.zeros(T, B, len(env.edges), device=dev) if env.noise_aware else None
        self.graph = None

    @torch.no_grad()
    def _body(self):
        env, net = self.env, self.net
        info = env.info
        self.stats.zero_()
        for t in range(self.T):
            obs, mask = env.o_obs, env.o_mask
            self.obs[t].copy_(obs)
            self.mask[t].copy_(mask)
            logits, value = net(obs, mask)
            logp_all = torch.log_softmax(logits, dim=1)
            a = torch.argmax(logits - torch.log(-torch.log(self.u[t])), dim=1)
            self.act[t].copy_(a)
            self.logp[t].copy_(logp_all.gather(1, a[:, None]).squeeze(1))
            self.val[t].copy_(value)
            env._act.copy_(a)
            env._pick.copy_(self.pick[t])
            if env.noise_aware:
                env._u1.copy_(self.u1[t])
                env._u2.copy_(self.u2[t])
            env._core(True)
            d, s = info["done"], info["success"]
            self.rew[t].copy_(env.o_reward)
            self.done[t].copy_(d)
            df, sf = d.float(), s.float()
            self.stats += torch.stack([df.sum(), sf.sum(), (info["cx"].float() * sf).sum(),
                                       (info["length"].float() * df).sum(),
                                       (info["cost"] * sf).sum()])
        self.next_val.copy_(net.value(env.o_obs))

    def run(self):
        env = self.env
        env._ensure_pool()
        self.u.uniform_(1e-12, 1.0, generator=self.gen)
        self.pick.random_(0, env.pool_size, generator=self.gen)
        if env.noise_aware:
            self.u1.uniform_(generator=self.gen)
            self.u2.uniform_(generator=self.gen)
        if env.use_graph:
            if self.graph is None:
                self.graph = capture_graph(self._body, env.state_tensors(), env.device)
            self.graph.replay()
        else:
            self._body()
        env._refresh_pool(self.T)


def save(path, net, opt, name, env_cfg, train_cfg, step, scramble_max):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"model": net.state_dict(), "optimizer": opt.state_dict(),
                "config": {"name": name, "env": env_cfg, "train": train_cfg,
                           "policy": net.config()},
                "step": step, "scramble_max": scramble_max}, path)


def train(name, env_cfg, train_cfg, device="cuda", out_root="models/v2", log_root="logs/v2"):
    torch.manual_seed(train_cfg["seed"])
    if not str(device).startswith("cuda") and "OMP_NUM_THREADS" not in os.environ:
        torch.set_num_threads(1)    # tiny tensors: intra-op threading only adds overhead
    model_dir = os.path.join(out_root, name)
    os.makedirs(model_dir, exist_ok=True)
    with open(os.path.join(model_dir, "config.json"), "w") as f:
        json.dump({"name": name, "env": env_cfg, "train": train_cfg}, f, indent=2)
    writer = SummaryWriter(os.path.join(log_root, name))

    B, T = train_cfg["num_envs"], train_cfg["horizon"]
    env = SynthesisEnv(**env_cfg, num_envs=B, device=device, seed=train_cfg["seed"],
                       scramble_max=train_cfg["curriculum_start"])
    net = ActorCritic(env.obs_dim, env.num_actions, train_cfg["hidden"],
                      train_cfg["layers"]).to(device)
    net.amp = train_cfg["amp"]
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    opt = torch.optim.Adam(net.parameters(), lr=train_cfg["lr"], eps=1e-5,
                           fused=str(device).startswith("cuda"))
    eval_set = make_eval_set(env_cfg, train_cfg["eval_targets"], device)

    A, D = env.num_actions, env.obs_dim
    roll = Rollout(env, net, T, seed=train_cfg["seed"] + 1)
    buf_obs, buf_mask, buf_act, buf_logp = roll.obs, roll.mask, roll.act, roll.logp
    buf_rew, buf_done, buf_val = roll.rew, roll.done, roll.val

    num_updates = math.ceil(train_cfg["total_steps"] / (B * T))
    mb_size = B * T // train_cfg["minibatches"]
    gamma, lam = env_cfg["gamma"], train_cfg["gae_lambda"]

    print(f"{'=' * 72}\n  v2 synthesis: {name}  topology={env_cfg['topology']} n={env.n} "
          f"actions={A} obs={D} noise_aware={env_cfg['noise_aware']}\n"
          f"  {num_updates} updates x {B * T:,} steps, policy "
          f"{sum(p.numel() for p in net.parameters()):,} params, device {device}, "
          f"cuda_graph={env.use_graph}\n{'=' * 72}")

    env.reset()
    global_step, t_start = 0, time.time()
    t_roll = t_upd = 0.0
    for update in range(1, num_updates + 1):
        if train_cfg["anneal_lr"]:
            for g in opt.param_groups:
                g["lr"] = train_cfg["lr"] * (1.0 - (update - 1) / num_updates)
        net.eval()
        t0 = time.time()
        roll.run()
        with torch.no_grad():
            acc = roll.stats
            next_val = roll.next_val
            adv = torch.zeros_like(buf_rew)
            last = torch.zeros(B, device=device)
            for t in reversed(range(T)):
                nv = next_val if t == T - 1 else buf_val[t + 1]
                nonterm = 1.0 - buf_done[t]
                delta = buf_rew[t] + gamma * nv * nonterm - buf_val[t]
                last = delta + gamma * lam * nonterm * last
                adv[t] = last
            ret = adv + buf_val
        global_step += B * T
        _sync(device)
        t1 = time.time()
        t_roll += t1 - t0

        net.train()
        f_obs, f_mask = buf_obs.view(-1, D), buf_mask.view(-1, A)
        f_act, f_logp = buf_act.view(-1), buf_logp.view(-1)
        f_adv, f_ret, f_val = adv.view(-1), ret.view(-1), buf_val.view(-1)
        clipfracs, kls = [], []
        for _ in range(train_cfg["epochs"]):
            perm = torch.randperm(B * T, device=device)
            for i in range(0, B * T, mb_size):
                mb = perm[i:i + mb_size]
                logits, value = net(f_obs[mb], f_mask[mb])
                logp, ent = log_prob_entropy(logits, f_act[mb])
                ratio = torch.exp(logp - f_logp[mb])
                mb_adv = f_adv[mb]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                pg = torch.max(-mb_adv * ratio,
                               -mb_adv * ratio.clamp(1 - train_cfg["clip"], 1 + train_cfg["clip"])).mean()
                v_loss = 0.5 * ((value - f_ret[mb]) ** 2).mean()
                ent = ent.mean()
                loss = pg + train_cfg["vf_coef"] * v_loss - train_cfg["ent_coef"] * ent
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), train_cfg["max_grad_norm"])
                opt.step()
                with torch.no_grad():
                    kls.append(((ratio - 1) - torch.log(ratio)).mean())
                    clipfracs.append(((ratio - 1).abs() > train_cfg["clip"]).float().mean())

        eps_n, succ_n, cx_sum, len_sum, cost_sum = acc.tolist()
        t_upd += time.time() - t1
        stats = {"eps": int(eps_n), "succ": int(succ_n), "cx": cx_sum, "len": len_sum,
                 "cost": cost_sum}
        # --- curriculum on scramble length ---
        succ_rate = stats["succ"] / max(1, stats["eps"])
        if (stats["eps"] >= B // 4 and succ_rate >= train_cfg["curriculum_success"]
                and env.scramble_max < env.scramble_full):
            env.set_scramble_max(min(env.scramble_full,
                                     math.ceil(env.scramble_max * train_cfg["curriculum_growth"]) + 1))

        sps = global_step / (time.time() - t_start)
        writer.add_scalar("train/success", succ_rate, global_step)
        writer.add_scalar("train/scramble_max", env.scramble_max, global_step)
        writer.add_scalar("train/sps", sps, global_step)
        writer.add_scalar("loss/policy", pg.item(), global_step)
        writer.add_scalar("loss/value", v_loss.item(), global_step)
        writer.add_scalar("loss/entropy", ent.item(), global_step)
        writer.add_scalar("loss/approx_kl", torch.stack(kls).mean().item(), global_step)
        writer.add_scalar("loss/clipfrac", torch.stack(clipfracs).mean().item(), global_step)
        if stats["succ"]:
            writer.add_scalar("train/mean_cx", stats["cx"] / stats["succ"], global_step)
            writer.add_scalar("train/mean_cost", stats["cost"] / stats["succ"], global_step)
        if stats["eps"]:
            writer.add_scalar("train/mean_length", stats["len"] / stats["eps"], global_step)

        if update % 10 == 0 or update == 1:
            mcx = stats["cx"] / max(1, stats["succ"])
            print(f"  [{update:5d}/{num_updates}] step={global_step:>13,}  succ={succ_rate:.3f}  "
                  f"cx={mcx:5.2f}  L={env.scramble_max:4d}  ent={ent.item():.3f}  "
                  f"kl={torch.stack(kls).mean().item():.4f}  SPS={sps:,.0f}  "
                  f"(rollout {t_roll:.0f}s, update {t_upd:.0f}s)", flush=True)

        if update % train_cfg["eval_every"] == 0 or update == num_updates:
            X, Z, R, optimum, calib = eval_set
            net.eval()
            res = rollout(net, env_cfg, X, Z, R, samples=1, device=device,
                          e1=calib[0] if calib else None, e2=calib[1] if calib else None)
            summ = summarize(res, optimum)
            for k, v in summ.items():
                writer.add_scalar(f"eval/{k}", v, global_step)
            print(f"  eval(held-out, greedy, scramble_max={env.scramble_max}): {json.dumps(summ)}",
                  flush=True)
        if update % train_cfg["checkpoint_every"] == 0:
            save(os.path.join(model_dir, f"step_{global_step}.pt"), net, opt, name, env_cfg,
                 train_cfg, global_step, env.scramble_max)
    save(os.path.join(model_dir, "final.pt"), net, opt, name, env_cfg, train_cfg,
         global_step, env.scramble_max)
    writer.close()
    print(f"  done: {global_step:,} steps in {time.time() - t_start:.0f}s -> {model_dir}/final.pt")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=sorted(PRESETS))
    p.add_argument("--name")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    for k, v in {**ENV_DEFAULTS, **TRAIN_DEFAULTS}.items():
        if isinstance(v, bool):
            p.add_argument(f"--{k}", type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
        elif v is None:
            p.add_argument(f"--{k}", type=float if k == "fail_penalty" else int, default=None)
        else:
            p.add_argument(f"--{k}", type=type(v), default=None)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    name, env_cfg, train_cfg = build_config(args)
    train(name, env_cfg, train_cfg, device=args.device)
