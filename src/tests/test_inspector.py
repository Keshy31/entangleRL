"""Tests for the Glass-Box Inspector and Playground generator."""
import os

from src.stabilizer.inspector import noise_detour_sweep, render_html, trace_episode
from src.stabilizer.policy import ActorCritic
from src.stabilizer.targets import ghz
from src.stabilizer.env import SynthesisEnv


def test_trace_episode_structure_and_shapes():
    env_kwargs = {"topology": "line3", "heldout_modulus": 10}
    env = SynthesisEnv(**env_kwargs, num_envs=1, device="cpu", cuda_graph=False)
    net = ActorCritic(env.obs_dim, env.num_actions, hidden=32, layers=2)
    x, z, r = ghz(3)
    tr = trace_episode(net, env_kwargs, x, z, r, "ghz", "GHZ_3", "test blurb", device="cpu")
    assert tr["id"] == "ghz"
    assert len(tr["steps"]) >= 1
    first = tr["steps"][0]
    assert len(first["generators"]) == 3
    assert len(first["single_q_ent"]) == 3
    assert first["heuristic_h"] >= 2.0 - 1e-5
    assert len(first["top_actions"]) >= 1


def test_noise_detour_sweep_flips_to_detour():
    sweep = noise_detour_sweep(device="cpu")
    assert sweep["topology"] == "full3"
    assert len(sweep["points"]) >= 10
    # At 0.1% hot coupler, direct 1-CX wins; at 20%, 3-CX detour wins.
    assert sweep["points"][0]["optimal"]["detours"] is False
    assert sweep["points"][-1]["optimal"]["detours"] is True
    assert sweep["points"][-1]["optimal"]["F"] > sweep["points"][-1]["direct"]["F"]


def test_render_html_writes_self_contained_file(tmp_path):
    out = tmp_path / "playground.html"
    path = render_html({"models": [], "noise_detour": noise_detour_sweep(device="cpu")}, out)
    assert os.path.exists(path)
    text = out.read_text(encoding="utf-8")
    assert "__PLAYGROUND_DATA__" not in text
    assert "EntangleRL" in text
