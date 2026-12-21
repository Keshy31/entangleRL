"""Actor-critic MLP over the canonical-tableau observation, with masked logits."""
import torch
import torch.nn as nn


def _layer(i, o, std=2 ** 0.5):
    lin = nn.Linear(i, o)
    nn.init.orthogonal_(lin.weight, std)
    nn.init.zeros_(lin.bias)
    return lin


def _mlp(inp, out, hidden, layers, out_std):
    mods, d = [], inp
    for _ in range(layers):
        mods += [_layer(d, hidden), nn.LayerNorm(hidden), nn.SiLU()]
        d = hidden
    mods.append(_layer(d, out, out_std))
    return nn.Sequential(*mods)


def sample_actions(logits, gen=None):
    """Gumbel-max sample and its log-prob (torch.distributions validation would sync)."""
    logp_all = torch.log_softmax(logits, dim=1)
    u = torch.rand(logits.shape, device=logits.device, generator=gen).clamp_(1e-12, 1.0)
    a = torch.argmax(logits - torch.log(-torch.log(u)), dim=1)
    return a, logp_all.gather(1, a[:, None]).squeeze(1)


def log_prob_entropy(logits, actions):
    logp_all = torch.log_softmax(logits, dim=1)
    ent = -(logp_all.exp() * logp_all).sum(1)
    return logp_all.gather(1, actions[:, None]).squeeze(1), ent


class ActorCritic(nn.Module):
    """Separate actor and critic MLPs. With `amp` set, the hidden layers run in
    bf16 on CUDA; the output layers always run in fp32."""

    def __init__(self, obs_dim, num_actions, hidden=512, layers=3):
        super().__init__()
        self.obs_dim, self.num_actions = obs_dim, num_actions
        self.hidden, self.layers = hidden, layers
        self.actor = _mlp(obs_dim, num_actions, hidden, layers, 0.01)
        self.critic = _mlp(obs_dim, 1, hidden, layers, 1.0)
        self.amp = False

    def _run(self, mlp, obs):
        if self.amp and obs.is_cuda:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = mlp[:-1](obs)
            return mlp[-1](h.float())
        return mlp(obs)

    def logits(self, obs, mask=None):
        out = self._run(self.actor, obs)
        if mask is not None:
            out = out.masked_fill(~mask, -1e9)
        return out

    def value(self, obs):
        return self._run(self.critic, obs).squeeze(-1)

    def forward(self, obs, mask=None):
        return self.logits(obs, mask), self.value(obs)

    def config(self):
        return {"obs_dim": self.obs_dim, "num_actions": self.num_actions,
                "hidden": self.hidden, "layers": self.layers}
