"""Named stabilizer targets: GHZ, graph states, and small QEC code states.

Generators are '+XZI'-style strings, qubit 0 first. Canonical tableaux are
the same objects the oracle and the RL policy consume.
"""
import torch

from src.stabilizer import tableau as tb
from src.stabilizer import topology as topo


def from_generators(stabs):
    """Canonical (X, Z, R) of one state from n independent generators."""
    n = len(stabs)
    x = torch.zeros(1, n, n, dtype=torch.bool)
    z = torch.zeros(1, n, n, dtype=torch.bool)
    r = torch.zeros(1, n, dtype=torch.bool)
    for i, s in enumerate(stabs):
        if len(s) != n + 1:
            raise ValueError(f"generator {s!r} does not match n={n}")
        r[0, i] = s[0] == "-"
        for q, p in enumerate(s[1:]):
            x[0, i, q] = p in "XY"
            z[0, i, q] = p in "ZY"
    return tb.canonicalize(x, z, r)[:3]


def ghz(n):
    """(|0...0> + |1...1>)/√2. One X-string and n-1 adjacent ZZ checks."""
    stabs = ["+" + "X" * n]
    for i in range(n - 1):
        chars = ["I"] * n
        chars[i] = chars[i + 1] = "Z"
        stabs.append("+" + "".join(chars))
    return from_generators(stabs)


def graph_state(n, edges):
    """Graph state of an undirected graph: K_v = X_v ∏_{u~v} Z_u."""
    nbr = {q: [] for q in range(n)}
    for a, b in edges:
        nbr[a].append(b)
        nbr[b].append(a)
    stabs = []
    for v in range(n):
        chars = ["I"] * n
        chars[v] = "X"
        for u in nbr[v]:
            chars[u] = "Z"
        stabs.append("+" + "".join(chars))
    return from_generators(stabs)


def product_bells(n):
    """n/2 disjoint Φ+ pairs on (0,1), (2,3), ... . Distinct from GHZ."""
    if n % 2:
        raise ValueError("product_bells needs even n")
    stabs = []
    for i in range(0, n, 2):
        xx = ["I"] * n
        zz = ["I"] * n
        xx[i] = xx[i + 1] = "X"
        zz[i] = zz[i + 1] = "Z"
        stabs += ["+" + "".join(xx), "+" + "".join(zz)]
    return from_generators(stabs)


def five_qubit_logical_zero():
    """Logical |0> of the 5-qubit perfect code (cyclic XZZXI plus logical Z)."""
    cyclic = "XZZXI"
    stabs = []
    for s in range(4):
        rot = cyclic[s:] + cyclic[:s]
        stabs.append("+" + rot)
    stabs.append("+" + "Z" * 5)
    return from_generators(stabs)


def catalog(n, edges):
    """Named targets that fit an n-qubit device. Graph states use `edges` as
    the *state* graph, which may differ from the device coupling map -- that
    is the compilation problem."""
    items = [
        ("ghz", ghz(n)),
        ("device_graph", graph_state(n, edges)),
        ("star", graph_state(n, [(0, q) for q in range(1, n)])),
    ]
    if n >= 3:
        items.append(("ring", graph_state(n, topo.ring(n))))
    if set(map(tuple, sorted(edges))) != set(topo.line(n)):
        items.append(("cluster_path", graph_state(n, topo.line(n))))
    if n == 4:
        items.append(("product_bells", product_bells(4)))
        # |00>_L of [[4,2,2]] with those Z_L is GHZ_4. |10>_L = X0 X1 |GHZ>.
        items.append(("code_422_10", from_generators(["+XXXX", "+ZZII", "-IZZI", "+IIZZ"])))
    if n == 5:
        items.append(("five_qubit_0", five_qubit_logical_zero()))
    return items
