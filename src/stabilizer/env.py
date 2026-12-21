"""
Batched GPU environment: disentangle an n-qubit stabilizer state to |0...0>.

Each of B environments holds a target stabilizer state. Actions are gates
on the device: {H, S, Sdg, X, Z} on every qubit and CX in both orientations
on every coupling-map edge. An episode succeeds when the state reaches
|0...0>; the preparation circuit is the reversed episode with every gate
inverted (H, X, Z, CX self-inverse; S <-> Sdg), so it has the same CX count
and the same cost.

Reward per step = -cost(gate) + gamma * Phi(s') - Phi(s), i.e. gate cost plus
potential-based shaping (Ng et al. 1999), which provably leaves the optimal
policy unchanged -- unlike the Moving-Goalpost Reward of the 2-qubit work,
whose record-based signal let gate-splitting go unpriced. The potential is
the negated remaining "work":
    Phi(s) = -shaping * ( h(s) + local_weight * #{q : qubit q not in a Z eigenstate} )
    h(s)   = max( w * sum_{e in T} S(cut_e),  sum_q S(q | rest) / 2 )
where S is the entanglement entropy (ebits), T is a spanning tree of the
coupling map and cut_e the bipartition made by removing tree edge e. A CX
changes the entropy of each cut it crosses by at most one ebit and leaves
every other cut alone, so with w = 1 / (max number of tree cuts one coupling
edge crosses) both terms -- hence h -- are lower bounds on the remaining CX
count. On a tree-shaped device (line, IBM T / heavy-hex) w = 1 and the first
term is the exact edge-cut bound. Phi(|0...0>) = 0.

The shaping uses its own discount, shaping_gamma = 1 by default: the RL
discount gamma (< 1) would otherwise pay (1 - gamma) * |Phi| per step for
idling in a high-potential state, which outbids the single-qubit gate cost
and teaches the policy to stall with free 1q gates. With shaping_gamma = 1
the shaping telescopes exactly over an episode, so the undiscounted episodic
objective (total gate cost) is unchanged.

Episodes that hit max_steps end as failures with an extra -fail_penalty.

Cost models:
    noise_aware=False: CX = 1, single-qubit gate = oneq_cost (CX count first).
    noise_aware=True:  each episode draws a device calibration (per-qubit
        1q error e1, per-edge 2q error e2, log-uniform); a gate costs
        -log(1 - e) / -log(1 - 0.01), so the return is the log of the
        circuit's estimated success probability (ESP) in units of a
        "typical" 1%-error CX. The calibration is part of the observation.

Targets: random scrambling circuits from |0...0> (all-to-all CX, so the
target distribution does not depend on the device), with the scramble length
drawn from [scramble_min, scramble_max] -- the trainer raises scramble_max
as a curriculum. States whose canonical hash is 0 mod heldout_modulus are
never used for training (a fixed partition of state space for held-out
evaluation).

Performance: `step` is free of host syncs and, on CUDA, is captured once as
a CUDA graph and replayed (the tableau update is hundreds of tiny kernels, so
launch overhead would otherwise dominate). Resets draw pre-scrambled,
pre-canonicalized targets from a pool via torch.where; random numbers are
drawn outside the graph. All returned tensors are persistent buffers that
the next `step` overwrites -- copy them if you need to keep them.
"""
import math

import torch

from src.stabilizer import tableau as tb
from src.stabilizer import topology as topo

ONE_Q_GATES = (tb.H, tb.S, tb.SDG, tb.X, tb.Z)
NOMINAL_CX_ERROR = 0.01


def capture_graph(fn, state, device):
    """CUDA-graph `fn`. The warm-up run (needed for lazy init) mutates `state`,
    so it is snapshotted and restored; capture itself executes nothing."""
    saved = [t.clone() for t in state]
    side = torch.cuda.Stream(device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        fn()
    torch.cuda.current_stream(device).wait_stream(side)
    for t, v in zip(state, saved):
        t.copy_(v)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    return graph


def build_actions(n, edges):
    """Action table for a device: list of (gate, qa, qb, undirected_edge_index or -1)."""
    actions = [(g, q, q, -1) for q in range(n) for g in ONE_Q_GATES]
    for ei, (a, b) in enumerate(edges):
        actions.append((tb.CX, a, b, ei))
        actions.append((tb.CX, b, a, ei))
    return actions


def action_names(actions):
    names = []
    for g, a, b, _ in actions:
        names.append(f"CX({a},{b})" if g == tb.CX else f"{tb.GATE_NAMES[g]}({a})")
    return names


class SynthesisEnv:
    def __init__(self, topology="line5", num_envs=1024, device="cuda", max_steps=None,
                 oneq_cost=0.01, shaping=1.0, local_weight=0.5, gamma=0.99,
                 shaping_gamma=1.0, fail_penalty=None, heldout_modulus=10, scramble_min=1,
                 scramble_max=None, noise_aware=False,
                 e1_range=(1e-4, 2e-3), e2_range=(2e-3, 5e-2), seed=0,
                 pool_size=None, pool_refresh=1 << 14, refresh_interval=256,
                 cuda_graph=True):
        self.topology = topology
        self.n, self.edges = topo.get(topology)
        n, E = self.n, len(self.edges)
        self.num_envs = B = num_envs
        self.device = dev = torch.device(device)
        self.max_steps = max_steps or (8 * n + 2 * n * n)
        self.oneq_cost = oneq_cost
        self.shaping = shaping
        self.local_weight = local_weight
        self.gamma = gamma
        self.shaping_gamma = shaping_gamma
        self.fail_penalty = fail_penalty if fail_penalty is not None else 2.0 * n
        self.heldout_modulus = heldout_modulus
        self.scramble_min = scramble_min
        self.scramble_full = 10 * n * n
        self.scramble_max = scramble_max or self.scramble_full
        self.noise_aware = noise_aware
        self.e1_range, self.e2_range = e1_range, e2_range
        self.gen = torch.Generator(device=dev).manual_seed(seed)
        self.use_graph = bool(cuda_graph) and dev.type == "cuda"

        self.actions = build_actions(n, self.edges)
        self.action_names = action_names(self.actions)
        self.num_actions = A = len(self.actions)
        self.act_gate = torch.tensor([a[0] for a in self.actions], device=dev)
        self.act_qa = torch.tensor([a[1] for a in self.actions], device=dev)
        self.act_qb = torch.tensor([a[2] for a in self.actions], device=dev)
        self.act_edge = torch.tensor([a[3] for a in self.actions], device=dev)
        self.act_is_cx = self.act_gate == tb.CX
        inv = []
        for g, a, b, _ in self.actions:
            want = (tb.INVERSE_GATE[g], a, b)
            inv.append(next(i for i, (g2, a2, b2, _) in enumerate(self.actions)
                            if (g2, a2, b2) == want))
        self.act_inverse = torch.tensor(inv, device=dev)

        tree = topo.spanning_tree(n, self.edges)
        self.cut_sides = [topo.edge_cut_side(n, tree, e) for e in tree]
        self.cut_weight = topo.cut_weight(n, self.edges, self.cut_sides)
        self._cut_specs = []
        for side in self.cut_sides:
            k = len(side)
            if side == list(range(k)):
                self._cut_specs.append(("prefix", k))
            elif side == list(range(n - k, n)):
                self._cut_specs.append(("prefix", n - k))
            elif k == 1:
                self._cut_specs.append(("single", side[0]))
            else:
                self._cut_specs.append(("subset", torch.tensor(side, device=dev)))

        self.obs_dim = 2 * n * n + n + len(self.cut_sides) + n + n + 1
        if noise_aware:
            self.obs_dim += n + E

        # Persistent state (updated in place so a captured graph stays valid).
        self.x, self.z, self.r = tb.zero_state(B, n, dev)
        self.step_count = torch.zeros(B, dtype=torch.long, device=dev)
        self.last_action = torch.full((B,), -1, dtype=torch.long, device=dev)
        self.ep_cost = torch.zeros(B, device=dev)
        self.ep_cx = torch.zeros(B, dtype=torch.long, device=dev)
        self.ep_gates = torch.zeros(B, dtype=torch.long, device=dev)
        self.cost_table = self._nominal_costs().expand(B, -1).clone()
        self.e1 = torch.full((B, n), e1_range[0], device=dev)
        self.e2 = torch.full((B, E), e2_range[0], device=dev)
        self.phi = torch.zeros(B, device=dev)
        self.done_mask = torch.zeros(B, dtype=torch.bool, device=dev)
        self.auto_reset = True
        # Persistent inputs / outputs.
        self._act = torch.zeros(B, dtype=torch.long, device=dev)
        self._pick = torch.zeros(B, dtype=torch.long, device=dev)
        self._u1 = torch.zeros(B, n, device=dev)
        self._u2 = torch.zeros(B, E, device=dev)
        self.o_obs = torch.zeros(B, self.obs_dim, device=dev)
        self.o_mask = torch.ones(B, A, dtype=torch.bool, device=dev)
        self.o_reward = torch.zeros(B, device=dev)
        self.info = {
            "done": torch.zeros(B, dtype=torch.bool, device=dev),
            "success": torch.zeros(B, dtype=torch.bool, device=dev),
            "cx": torch.zeros(B, dtype=torch.long, device=dev),
            "gates": torch.zeros(B, dtype=torch.long, device=dev),
            "cost": torch.zeros(B, device=dev),
            "length": torch.zeros(B, dtype=torch.long, device=dev),
            "finished": self.done_mask,
        }
        self._graphs = {}
        # Reset pool: scrambling is launch-bound (one kernel group per gate
        # layer whatever the batch size), so targets are scrambled in large
        # batches ahead of time. pool_refresh entries are replaced every
        # refresh_interval steps; the whole pool is rebuilt (in place) when
        # the curriculum changes scramble_max.
        self.pool_size = pool_size or max(1 << 17, 8 * B)
        self.pool_refresh, self.refresh_interval = pool_refresh, refresh_interval
        self._pool = None
        self._pool_ptr = 0
        self._steps_since_refresh = 0

    # ------------------------------------------------------------------ costs
    def _nominal_costs(self):
        c = torch.where(self.act_is_cx, torch.tensor(1.0, device=self.device),
                        torch.tensor(self.oneq_cost, device=self.device))
        return c[None, :]

    def _log_uniform(self, u, lo, hi):
        return torch.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))

    def _costs_from_calibration(self, e1, e2):
        norm = -math.log(1.0 - NOMINAL_CX_ERROR)
        c1 = -torch.log1p(-e1) / norm                       # (k, n)
        c2 = -torch.log1p(-e2) / norm                       # (k, E)
        k = e1.shape[0]
        return torch.where(self.act_is_cx[None, :],
                           c2.gather(1, self.act_edge.clamp(min=0).expand(k, -1)),
                           c1.gather(1, self.act_qa.expand(k, -1)))

    def _sample_calibration(self, idx):
        k = idx.numel()
        u1 = torch.rand((k, self.n), device=self.device, generator=self.gen)
        u2 = torch.rand((k, len(self.edges)), device=self.device, generator=self.gen)
        self.set_calibration(idx, self._log_uniform(u1, *self.e1_range),
                             self._log_uniform(u2, *self.e2_range))

    def set_calibration(self, idx, e1, e2):
        """Install per-env error rates and the matching -log(1-e) cost table."""
        self.e1[idx], self.e2[idx] = e1, e2
        self.cost_table[idx] = self._costs_from_calibration(e1, e2)

    # -------------------------------------------------------------- targets
    def sample_targets(self, count):
        """Fresh training targets: (x, z, r) of `count` scrambled, non-held-out, nonzero states."""
        n, dev = self.n, self.device
        x, z, r = tb.zero_state(count, n, dev)
        lo, hi = self.scramble_min, max(self.scramble_min, self.scramble_max)
        lengths = torch.randint(lo, hi + 1, (count,), device=dev, generator=self.gen)
        tb.scramble(x, z, r, lengths, generator=self.gen)
        for _ in range(64):
            X, Z, R, _ = tb.canonicalize(x, z, r)
            bad = tb.is_zero_state(x, r) | tb.heldout_mask(X, Z, R, self.heldout_modulus)
            if not bad.any():
                break
            idx = bad.nonzero(as_tuple=True)[0]
            xs, zs, rs = x[idx], z[idx], r[idx]
            tb.scramble(xs, zs, rs, torch.ones(idx.numel(), dtype=torch.long, device=dev),
                        generator=self.gen)
            x[idx], z[idx], r[idx] = xs, zs, rs
        return x, z, r

    def _pool_entries(self, count):
        """Canonical tableaux plus precomputed features (see `_features`)."""
        return self._features(*self.sample_targets(count))

    def _ensure_pool(self):
        if self._pool is None:
            self._pool = self._pool_entries(self.pool_size)
            self._pool_ptr = 0

    def set_scramble_max(self, length):
        self.scramble_max = int(length)
        if self._pool is not None:
            for dst, src in zip(self._pool, self._pool_entries(self.pool_size)):
                dst.copy_(src)
            self._pool_ptr = 0

    def _refresh_pool(self, steps=1):
        self._steps_since_refresh += steps
        if (self._pool is None or self.pool_refresh <= 0
                or self._steps_since_refresh < self.refresh_interval):
            return
        self._steps_since_refresh = 0
        k = min(self.pool_refresh, self.pool_size)
        sl = torch.arange(self._pool_ptr, self._pool_ptr + k, device=self.device) % self.pool_size
        for dst, src in zip(self._pool, self._pool_entries(k)):
            dst[sl] = src
        self._pool_ptr = (self._pool_ptr + k) % self.pool_size

    # ---------------------------------------------------------- reset / load
    def _install(self, idx, x, z, r):
        self.x[idx], self.z[idx], self.r[idx] = x, z, r
        self.step_count[idx] = 0
        self.last_action[idx] = -1
        self.ep_cost[idx] = 0.0
        self.ep_cx[idx] = 0
        self.ep_gates[idx] = 0
        if self.noise_aware:
            self._sample_calibration(idx)

    def _refresh_outputs(self):
        feats = self._features(self.x, self.z, self.r)
        self.phi.copy_(feats[-1])
        self._write_obs(feats)
        self._write_mask()
        return self.o_obs

    def load(self, x, z, r, e1=None, e2=None):
        """Evaluation: install exactly B given targets (and calibrations), no auto-reset."""
        idx = torch.arange(self.num_envs, device=self.device)
        self._install(idx, x.to(self.device), z.to(self.device), r.to(self.device))
        if e1 is not None:
            self.set_calibration(idx, e1.to(self.device), e2.to(self.device))
        self.auto_reset = False
        self.done_mask.zero_()
        return self._refresh_outputs()

    def reset(self):
        self._ensure_pool()
        idx = torch.arange(self.num_envs, device=self.device)
        pick = torch.randint(0, self.pool_size, (self.num_envs,), device=self.device,
                             generator=self.gen)
        self._install(idx, self._pool[0][pick], self._pool[1][pick], self._pool[2][pick])
        self.auto_reset = True
        self.done_mask.zero_()
        return self._refresh_outputs()

    # --------------------------------------------------------- observation
    def _features(self, x, z, r):
        """[X, Z, R (canonical), tree-cut entropies, single-qubit entropies, not_z, phi]."""
        X, Z, R, prefix_rank = tb.canonicalize(x, z, r)
        pre = tb.cut_entropies(prefix_rank)
        q_ent = tb.single_qubit_entropies(X, Z)
        cols = []
        for kind, v in self._cut_specs:
            if kind == "prefix":
                cols.append(pre[:, v - 1])
            elif kind == "single":
                cols.append(q_ent[:, v])
            else:
                cols.append(tb.subset_rank(X, Z, v) - v.numel())
        cut = torch.stack(cols, 1).float()
        q_ent = q_ent.float()
        h = torch.maximum(cut.sum(1) * self.cut_weight, q_ent.sum(1) / 2)
        not_z = X.any(1)                                    # (B, n): qubit has X/Y support
        phi = -self.shaping * (h + self.local_weight * not_z.float().sum(1))
        return [X, Z, R, cut, q_ent, not_z, phi]

    def _write_obs(self, feats):
        X, Z, R, cut, q_ent, not_z, _ = feats
        n = self.n
        parts = [X.flatten(1).float(), Z.flatten(1).float(), R.float(),
                 cut / (n / 2), q_ent, not_z.float(),
                 (self.step_count.float() / self.max_steps)[:, None]]
        if self.noise_aware:
            lo1, hi1 = (math.log(v) for v in self.e1_range)
            lo2, hi2 = (math.log(v) for v in self.e2_range)
            parts.append((torch.log(self.e1) - lo1) / (hi1 - lo1))
            parts.append((torch.log(self.e2) - lo2) / (hi2 - lo2))
        self.o_obs.copy_(torch.cat(parts, 1))

    def _write_mask(self):
        """Block the exact inverse of the previous gate (no-op pairs)."""
        blocked = self.act_inverse[self.last_action.clamp(min=0)]
        self.o_mask.fill_(True)
        self.o_mask.scatter_(1, blocked[:, None], (self.last_action < 0)[:, None])

    def action_mask(self):
        """(B, A) bool, True = allowed (persistent buffer, valid until the next step)."""
        return self.o_mask

    # ----------------------------------------------------------------- step
    def _core(self, auto_reset):
        """One synchronous-free step on the persistent buffers."""
        a = self._act
        tb.apply_gates(self.x, self.z, self.r, self.act_gate[a], self.act_qa[a], self.act_qb[a])
        cost = self.cost_table.gather(1, a[:, None]).squeeze(1)
        self.ep_cost += cost
        self.ep_cx += self.act_is_cx[a].long()
        self.ep_gates += 1
        self.step_count += 1

        feats = self._features(self.x, self.z, self.r)
        phi_new = feats[-1]
        success = tb.is_zero_state(self.x, self.r)
        truncated = (self.step_count >= self.max_steps) & ~success
        if not auto_reset:
            live = ~self.done_mask
            success = success & live
            truncated = truncated & live
        done = success | truncated
        reward = (-cost + self.shaping_gamma * phi_new - self.phi
                  - truncated.float() * self.fail_penalty)
        if not auto_reset:
            reward = torch.where(live, reward, torch.zeros_like(reward))
        self.o_reward.copy_(reward)
        info = self.info
        info["done"].copy_(done)
        info["success"].copy_(success)
        info["cx"].copy_(self.ep_cx)
        info["gates"].copy_(self.ep_gates)
        info["cost"].copy_(self.ep_cost)
        info["length"].copy_(self.step_count)

        if auto_reset:
            d1, d3 = done[:, None], done[:, None, None]
            fresh = [t[self._pick] for t in self._pool]
            self.x.copy_(torch.where(d3, fresh[0], self.x))
            self.z.copy_(torch.where(d3, fresh[1], self.z))
            self.r.copy_(torch.where(d1, fresh[2], self.r))
            feats = [torch.where(done.view(-1, *([1] * (f.dim() - 1))), p, f)
                     for f, p in zip(feats, fresh)]
            self.step_count.masked_fill_(done, 0)
            self.last_action.copy_(torch.where(done, torch.full_like(a, -1), a))
            self.ep_cost.masked_fill_(done, 0.0)
            self.ep_cx.masked_fill_(done, 0)
            self.ep_gates.masked_fill_(done, 0)
            if self.noise_aware:
                e1 = self._log_uniform(self._u1, *self.e1_range)
                e2 = self._log_uniform(self._u2, *self.e2_range)
                self.e1.copy_(torch.where(d1, e1, self.e1))
                self.e2.copy_(torch.where(d1, e2, self.e2))
                self.cost_table.copy_(torch.where(d1, self._costs_from_calibration(e1, e2),
                                                  self.cost_table))
        else:
            self.done_mask |= done
            self.last_action.copy_(a)
        self.phi.copy_(feats[-1])
        self._write_obs(feats)
        self._write_mask()

    def state_tensors(self):
        """Every persistent tensor `_core` mutates (for snapshot/restore around graph warm-up)."""
        return [self.x, self.z, self.r, self.step_count, self.last_action, self.ep_cost,
                self.ep_cx, self.ep_gates, self.cost_table, self.e1, self.e2, self.phi,
                self.done_mask, self.o_obs, self.o_mask, self.o_reward]

    def _capture(self, auto_reset):
        return capture_graph(lambda: self._core(auto_reset), self.state_tensors(), self.device)

    def step(self, actions):
        """Returns obs, reward, done, info -- persistent buffers overwritten by the next step."""
        self._act.copy_(actions)
        if self.auto_reset:
            self._ensure_pool()
            self._pick.random_(0, self.pool_size, generator=self.gen)
            if self.noise_aware:
                self._u1.uniform_(generator=self.gen)
                self._u2.uniform_(generator=self.gen)
        if self.use_graph:
            graph = self._graphs.get(self.auto_reset)
            if graph is None:
                graph = self._graphs[self.auto_reset] = self._capture(self.auto_reset)
            graph.replay()
        else:
            self._core(self.auto_reset)
        if self.auto_reset:
            self._refresh_pool()
        return self.o_obs, self.o_reward, self.info["done"], self.info
