"""Device coupling maps (undirected edges; CX is allowed in both directions on an edge)."""


def line(n):
    return [(i, i + 1) for i in range(n - 1)]


def ring(n):
    return line(n) + [(n - 1, 0)]


def grid(rows, cols):
    edges = []
    for r in range(rows):
        for c in range(cols):
            q = r * cols + c
            if c + 1 < cols:
                edges.append((q, q + 1))
            if r + 1 < rows:
                edges.append((q, q + cols))
    return edges


def full(n):
    return [(a, b) for a in range(n) for b in range(a + 1, n)]


# IBM 5-qubit "T" devices (Lima, Belem, Quito) and 7-qubit "H" heavy-hex
# fragment (Falcon r5.11H: Jakarta, Lagos, Perth, Nairobi).
IBM_T5 = [(0, 1), (1, 2), (1, 3), (3, 4)]
IBM_H7 = [(0, 1), (1, 2), (1, 3), (3, 5), (4, 5), (5, 6)]


def get(name):
    """Parse a topology name -> (num_qubits, undirected edge list).

    Names: line<n>, ring<n>, full<n>, grid<r>x<c>, t5 (IBM T), h7 (IBM heavy-hex).
    """
    if name == "t5":
        return 5, list(IBM_T5)
    if name == "h7":
        return 7, list(IBM_H7)
    for prefix, fn in (("line", line), ("ring", ring), ("full", full)):
        if name.startswith(prefix):
            n = int(name[len(prefix):])
            return n, fn(n)
    if name.startswith("grid"):
        r, c = (int(v) for v in name[4:].split("x"))
        return r * c, grid(r, c)
    raise ValueError(f"unknown topology {name!r}")


def spanning_tree(n, edges):
    """BFS spanning tree from qubit 0 (the graph itself when it is already a tree)."""
    adj = {q: [] for q in range(n)}
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    seen, order, tree = {0}, [0], []
    for q in order:
        for p in sorted(adj[q]):
            if p not in seen:
                seen.add(p)
                order.append(p)
                tree.append((min(q, p), max(q, p)))
    if len(seen) != n:
        raise ValueError("coupling map is not connected")
    return tree


def is_tree(n, edges):
    return len(edges) == n - 1 and len(spanning_tree(n, edges)) == n - 1


def edge_cut_side(n, tree, edge):
    """Qubits on the smaller side of the bipartition made by removing `edge` from `tree`."""
    adj = {q: [] for q in range(n)}
    for a, b in tree:
        if (a, b) != edge:
            adj[a].append(b)
            adj[b].append(a)
    side, stack = {edge[0]}, [edge[0]]
    while stack:
        for p in adj[stack.pop()]:
            if p not in side:
                side.add(p)
                stack.append(p)
    other = set(range(n)) - side
    return sorted(side if len(side) <= len(other) else other)


def cut_weight(n, edges, sides):
    """1 / (max number of the given cuts any single coupling edge crosses), so
    that sum(weight * S(cut)) is a lower bound on the CX count (a CX changes
    the entropy of each cut it crosses by at most one ebit, and no other)."""
    worst = 0
    for a, b in edges:
        worst = max(worst, sum((a in s) != (b in s) for s in map(set, sides)))
    return 1.0 / max(1, worst)


def directed(edges):
    """Both CX orientations for every undirected edge."""
    return [(a, b) for a, b in edges] + [(b, a) for a, b in edges]


def num_stabilizer_states(n):
    """|Stab_n| = 2^n * prod_{k=1..n} (2^k + 1)."""
    total = 2 ** n
    for k in range(1, n + 1):
        total *= 2 ** k + 1
    return total
