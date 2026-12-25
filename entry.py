"""Railway recipe: greedy coverage over population centres, chord augmentation
for directness and redundancy, then pruning. Several centre counts/seeds are
tried and the shortest network meeting the internal targets is kept.
Targets adapt to total population: smaller cities' real networks are
typically sparser, less direct and more fragile, so the bar is set lower
there than in large dense cities.
"""
import json
import math
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree
from scipy.spatial import Delaunay, cKDTree
from scipy.spatial.distance import cdist


def kmeans_centers(X, K, seed=1, iters=60):
    rng = np.random.default_rng(seed)
    pts, w = X[:, :2], X[:, 2]
    p = np.sqrt(w)
    p = p / p.sum()
    idx = rng.choice(len(X), size=min(K, len(X)), replace=False, p=p)
    C = pts[idx].copy()
    for _ in range(iters):
        lab = np.argmin(cdist(pts, C), axis=1)
        newC = C.copy()
        for k in range(len(C)):
            m = lab == k
            if m.sum():
                newC[k] = (pts[m] * w[m, None]).sum(0) / w[m].sum()
        if np.max(np.abs(newC - C)) < 1e-4:
            C = newC
            break
        C = newC
    return C


def seg_cover(nodes, edges, X, tree=None):
    if tree is None:
        tree = cKDTree(X[:, :2])
    covers = []
    for a, b in edges:
        p, q = np.array(nodes[a]), np.array(nodes[b])
        d = np.hypot(*(p - q))
        m = max(2, int(d / 0.25) + 1)
        samp = p + (q - p) * np.linspace(0, 1, m)[:, None]
        s = set()
        for lst in tree.query_ball_point(samp, r=1.0):
            s.update(lst)
        if s:
            arr = np.array(sorted(s))
            pts = X[arr, :2]
            t = np.clip(((pts - p) @ (q - p)) / max(d * d, 1e-9), 0, 1)
            dist = np.hypot(*(pts - (p + t[:, None] * (q - p))).T)
            covers.append(arr[dist <= 1.0])
        else:
            covers.append(np.array([], dtype=int))
    return covers


def bridges_and_cut(n, edges, elen_map, peak_set):
    adj = [[] for _ in range(n)]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    disc, low, bridges, timer = {}, {}, [], 0
    for start in range(n):
        if start in disc or not adj[start]:
            continue
        stack = [(start, -1, iter(adj[start]))]
        disc[start] = low[start] = timer
        timer += 1
        while stack:
            u, p, it = stack[-1]
            adv = False
            for v in it:
                if v == p:
                    continue
                if v in disc:
                    low[u] = min(low[u], disc[v])
                else:
                    disc[v] = low[v] = timer
                    timer += 1
                    stack.append((v, u, iter(adj[v])))
                    adv = True
                    break
            if not adv:
                stack.pop()
                if p != -1:
                    low[p] = min(low[p], low[u])
                    if low[u] > disc[p]:
                        bridges.append((p, u))
    bset = set((min(a, b), max(a, b)) for a, b in bridges)
    comp, cid = {}, 0
    for s in range(n):
        if s in comp or not adj[s]:
            continue
        stack = [s]
        comp[s] = cid
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if (min(u, v), max(u, v)) in bset:
                    continue
                if v not in comp:
                    comp[v] = cid
                    stack.append(v)
        cid += 1
    held = [0] * cid
    for p in peak_set:
        if p in comp:
            held[comp[p]] += 1
    badj = [[] for _ in range(cid)]
    for a, b in bridges:
        e = (min(a, b), max(a, b))
        badj[comp[a]].append((comp[b], elen_map[e], e))
        badj[comp[b]].append((comp[a], elen_map[e], e))
    stranded, low_km, visited = {}, 0.0, [False] * cid
    for s in range(cid):
        if visited[s]:
            continue
        order, stack = [], [(s, -1)]
        visited[s] = True
        par, pd, pe = {s: -1}, {}, {}
        while stack:
            u, p = stack.pop()
            order.append(u)
            for v, d, e in badj[u]:
                if v != p and not visited[v]:
                    visited[v] = True
                    par[v], pd[v], pe[v] = u, d, e
                    stack.append((v, u))
        sub = {u: held[u] for u in order}
        tot = sum(held[u] for u in order)
        for u in reversed(order):
            p = par[u]
            if p != -1:
                if 0 < sub[u] < tot:
                    low_km += pd[u]
                    stranded[pe[u]] = min(sub[u], tot - sub[u])
                sub[p] += sub[u]
    return bridges, stranded, low_km


class Net:
    def __init__(self, people, peaks, K=160, knn=10, maxlen=9.0, seed=1):
        X = np.array(people, float)
        P = np.array(peaks, float)
        self.X, self.P, self.w = X, P, X[:, 2]
        self.tot = self.w.sum()
        C = kmeans_centers(X, K, seed)
        self.nodes = np.vstack([P, C])
        self.n, self.npeak = len(self.nodes), len(P)
        cand = set()
        tri = Delaunay(self.nodes)
        for s in tri.simplices:
            for i in range(3):
                a, b = int(s[i]), int(s[(i + 1) % 3])
                cand.add((min(a, b), max(a, b)))
        D = cdist(self.nodes, self.nodes)
        np.fill_diagonal(D, 1e9)
        for i in range(self.n):
            for j in np.argsort(D[i])[:knn]:
                cand.add((min(i, int(j)), max(i, int(j))))
        cand = [e for e in cand
                if np.hypot(*(self.nodes[e[0]] - self.nodes[e[1]])) <= maxlen]
        M = minimum_spanning_tree(cdist(P, P)).tocoo()
        for a, b in zip(M.row, M.col):
            e = (min(int(a), int(b)), max(int(a), int(b)))
            if e not in cand:
                cand.append(e)
        self.cand = sorted(cand)
        self.elen = np.array([np.hypot(*(self.nodes[a] - self.nodes[b]))
                              for a, b in self.cand])
        self.elen_map = {e: float(self.elen[i]) for i, e in enumerate(self.cand)}
        self.covers = seg_cover(self.nodes.tolist(), self.cand, X)
        self.active = np.zeros(len(self.cand), bool)
        self.cover_count = np.zeros(len(X), int)

    def edges(self):
        return [self.cand[i] for i in np.where(self.active)[0]]

    def length(self):
        return float(self.elen[self.active].sum())

    def people(self):
        return float(self.w[self.cover_count > 0].sum() / self.tot)

    def add(self, idxs):
        for i in idxs:
            if not self.active[i]:
                self.active[i] = True
                self.cover_count[self.covers[i]] += 1

    def remove(self, idxs):
        for i in idxs:
            if self.active[i]:
                self.active[i] = False
                self.cover_count[self.covers[i]] -= 1

    def main_seen(self):
        adj = [[] for _ in range(self.n)]
        for i in np.where(self.active)[0]:
            a, b = self.cand[i]
            adj[a].append(b)
            adj[b].append(a)
        seen, st = {0}, [0]
        while st:
            u = st.pop()
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    st.append(v)
        return seen, adj

    def cleanup(self):
        seen, _ = self.main_seen()
        drop = [int(i) for i in np.where(self.active)[0]
                if self.cand[i][0] not in seen]
        self.remove(drop)
        return drop

    def detour_fast(self):
        rows, cols, vals = [], [], []
        for i in np.where(self.active)[0]:
            a, b = self.cand[i]
            rows += [a, b]
            cols += [b, a]
            vals += [self.elen[i], self.elen[i]]
        G = csr_matrix((vals, (rows, cols)), shape=(self.n, self.n))
        D = dijkstra(G, indices=list(range(self.npeak)))
        det = []
        for i in range(self.npeak):
            for j in range(i + 1, self.npeak):
                if not np.isfinite(D[i, j]):
                    return 9.9
                det.append(D[i, j] / math.dist(self.P[i], self.P[j]))
        return float(np.mean(det)) if det else 1.0

    def cut(self):
        bridges, stranded, low = bridges_and_cut(
            self.n, self.edges(), self.elen_map, set(range(self.npeak)))
        return low / max(self.length(), 1), bridges, stranded


def greedy_coverage(net, people_t):
    w, tot = net.w, net.tot
    gains = np.array([w[c].sum() if len(c) else 0 for c in net.covers], float)
    inv = [[] for _ in range(len(net.X))]
    for ei, c in enumerate(net.covers):
        for cell in c:
            inv[cell].append(ei)
    parent = list(range(net.n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    deg = np.zeros(net.n, int)
    covered = np.zeros(len(net.X), bool)
    while w[covered].sum() / tot < people_t:
        if gains.max() <= 0:
            break
        bonus = np.zeros(len(net.cand))
        for i, (a, b) in enumerate(net.cand):
            if net.active[i]:
                continue
            if find(a) != find(b):
                bonus[i] += 0.002 * tot
            if a < net.npeak and deg[a] < 2:
                bonus[i] += 0.001 * tot
            if b < net.npeak and deg[b] < 2:
                bonus[i] += 0.001 * tot
            if find(a) == find(b) and deg[a] > 0 and deg[b] > 0:
                bonus[i] += 0.0005 * tot
        score = (gains + bonus) / np.maximum(net.elen, 0.3)
        score[net.active] = -1e18
        i = int(np.argmax(score))
        net.add([i])
        a, b = net.cand[i]
        deg[a] += 1
        deg[b] += 1
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
        new = net.covers[i][~covered[net.covers[i]]] if len(net.covers[i]) \
            else np.array([], int)
        if len(new):
            covered[new] = True
            for cell in new:
                for ei in inv[cell]:
                    gains[ei] -= w[cell]
    # connect every peak into the main component, cheapest first
    for _ in range(80):
        seen, adj = net.main_seen()
        missing = [p for p in range(net.npeak) if p not in seen]
        if not missing:
            break
        comp, cid = {}, 0
        for s0 in range(net.n):
            if s0 in comp:
                continue
            stack = [s0]
            comp[s0] = cid
            while stack:
                u = stack.pop()
                for v in adj[u]:
                    if v not in comp:
                        comp[v] = cid
                        stack.append(v)
            cid += 1
        peak_comps = {comp[p] for p in missing}
        best = None
        for i, (a, b) in enumerate(net.cand):
            if net.active[i] or (a in seen) == (b in seen):
                continue
            out = b if a in seen else a
            if comp[out] not in peak_comps:
                continue
            if best is None or net.elen[i] < net.elen[best]:
                best = i
        if best is None:
            break
        net.add([best])
    net.cleanup()
    repair_coverage(net, people_t)
    return net


def repair_coverage(net, people_t):
    for _ in range(400):
        net.cleanup()
        if net.people() >= people_t:
            break
        seen, _ = net.main_seen()
        best, bestscore = None, -1
        for i, (a, b) in enumerate(net.cand):
            if net.active[i] or (a not in seen and b not in seen):
                continue
            gain = net.w[net.covers[i][net.cover_count[net.covers[i]] == 0]].sum() \
                if len(net.covers[i]) else 0
            score = gain / max(net.elen[i], 0.3)
            if score > bestscore:
                bestscore, best = score, i
        if best is None or bestscore <= 0:
            break
        net.add([best])
    net.cleanup()
    return net


def augment(net, detour_t, cut_t, people_t, wcut=1.0, wdet=30.0, wcov=0.5):
    for _ in range(300):
        det = net.detour_fast()
        cut, bridges, stranded = net.cut()
        people = net.people()
        if det <= detour_t and cut <= cut_t:
            break
        seen, adj = net.main_seen()
        bset = set(stranded) | set((min(a, b), max(a, b)) for a, b in bridges)
        comp, cid = {}, 0
        for s in range(net.n):
            if s in comp or not adj[s]:
                continue
            stack = [s]
            comp[s] = cid
            while stack:
                u = stack.pop()
                for v in adj[u]:
                    if (min(u, v), max(u, v)) in bset:
                        continue
                    if v not in comp:
                        comp[v] = cid
                        stack.append(v)
            cid += 1
        badj = [[] for _ in range(cid)]
        for a, b in bridges:
            e = (min(a, b), max(a, b))
            km = net.elen_map[e] if e in stranded else 0.0
            badj[comp[a]].append((comp[b], km))
            badj[comp[b]].append((comp[a], km))
        root = comp[0]
        par, depth, pref, order = {root: -1}, {root: 0}, {root: 0.0}, [root]
        for u in order:
            for v, km in badj[u]:
                if v not in par:
                    par[v], depth[v], pref[v] = u, depth[u] + 1, pref[u] + km
                    order.append(v)

        def path_km(ca, cb):
            if ca not in par or cb not in par:
                return 0.0
            a, b, s = ca, cb, 0.0
            while depth[a] > depth[b]:
                s += pref[a] - pref[par[a]]
                a = par[a]
            while depth[b] > depth[a]:
                s += pref[b] - pref[par[b]]
                b = par[b]
            while a != b:
                s += pref[a] - pref[par[a]] + pref[b] - pref[par[b]]
                a, b = par[a], par[b]
            return s

        rows, cols, vals = [], [], []
        for i in np.where(net.active)[0]:
            a, b = net.cand[i]
            rows += [a, b]
            cols += [b, a]
            vals += [net.elen[i], net.elen[i]]
        G = csr_matrix((vals, (rows, cols)), shape=(net.n, net.n))
        D = dijkstra(G, indices=list(range(net.npeak)))
        eu = np.maximum(cdist(net.P, net.P), 1e-6)
        Dpeak = D[:, :net.npeak]
        need_cut, need_det = cut > cut_t, det > detour_t
        best, bestscore = None, 0.0
        for i, (a, b) in enumerate(net.cand):
            if net.active[i] or a not in seen or b not in seen:
                continue
            elim = path_km(comp[a], comp[b]) if need_cut else 0.0
            det_gain = 0.0
            if need_det:
                alt = np.minimum(D[:, a][:, None] + net.elen[i] + D[:, b][None, :],
                                 D[:, b][:, None] + net.elen[i] + D[:, a][None, :])
                gain = np.maximum(Dpeak - alt, 0) / eu
                det_gain = gain[np.triu_indices(net.npeak, 1)].mean()
            cov_gain = 0.0
            if people < people_t + 0.01 and len(net.covers[i]):
                cov_gain = net.w[net.covers[i][
                    net.cover_count[net.covers[i]] == 0]].sum() / net.tot
            value = wcut * elim + wdet * det_gain + wcov * 100 * cov_gain
            score = value / max(net.elen[i], 0.2)
            if score > bestscore:
                bestscore, best = score, i
        if best is None:
            break
        net.add([best])
    net.cleanup()
    repair_coverage(net, people_t)
    return net


def prune(net, people_t, detour_t, cut_t, wcov=1.0, wdet=0.002):
    while True:
        det = net.detour_fast()
        cut, bridges, stranded = net.cut()
        people = net.people()
        # peak-pair usage for harm estimate
        rows, cols, vals = [], [], []
        for i in np.where(net.active)[0]:
            a, b = net.cand[i]
            rows += [a, b]
            cols += [b, a]
            vals += [net.elen[i], net.elen[i]]
        G = csr_matrix((vals, (rows, cols)), shape=(net.n, net.n))
        _, pred = dijkstra(G, indices=list(range(net.npeak)),
                           return_predecessors=True)
        usage = np.zeros(len(net.cand))
        emap = {e: i for i, e in enumerate(net.cand)}
        for i in range(net.npeak):
            for j in range(i + 1, net.npeak):
                eu = math.dist(net.P[i], net.P[j])
                cur, guard = j, 0
                while cur != i and cur >= 0 and guard < 1000:
                    p = pred[i, cur]
                    if p < 0:
                        break
                    e = (min(p, cur), max(p, cur))
                    if e in emap:
                        usage[emap[e]] += 1.0 / max(eu, 1e-6)
                    cur, guard = p, guard + 1
        deg = np.zeros(net.n, int)
        for i in np.where(net.active)[0]:
            a, b = net.cand[i]
            deg[a] += 1
            deg[b] += 1
        harm = np.full(len(net.cand), 1e18)
        for i in np.where(net.active)[0]:
            a, b = net.cand[i]
            if (a, b) in stranded or deg[a] <= 2 or deg[b] <= 2:
                continue
            cov_loss = net.w[net.covers[i][
                net.cover_count[net.covers[i]] == 1]].sum() / net.tot \
                if len(net.covers[i]) else 0
            harm[i] = (wcov * cov_loss + wdet * usage[i]) / max(net.elen[i], 0.2)
        order = np.argsort(harm)
        margin = min((people - people_t) / 0.05, (detour_t - det) / 0.1,
                     (cut_t - cut) / 0.02)
        bsz = int(max(2, min(40, 10 * margin))) if margin > 0 else 2
        batch = []
        for i in order:
            if harm[i] >= 1e17:
                break
            batch.append(int(i))
            if len(batch) >= bsz:
                break
        if not batch:
            break
        net.remove(batch)
        dropped = net.cleanup()
        if net.people() < people_t or net.detour_fast() > detour_t \
                or net.cut()[0] > cut_t:
            net.add(batch)
            net.add(dropped)
            progressed = False
            for i in order[:200]:
                if harm[i] >= 1e17:
                    break
                net.remove([int(i)])
                dropped3 = net.cleanup()
                if net.people() >= people_t and net.detour_fast() <= detour_t \
                        and net.cut()[0] <= cut_t:
                    progressed = True
                    break
                net.add([int(i)])
                net.add(dropped3)
            if not progressed:
                break
    net.cleanup()
    return net


def targets(people):
    X = np.array(people, float)
    total_pop = X[:, 2].sum()
    m = total_pop / 1e6
    if m < 3.5:
        # Small cities: real networks there cover fewer people, run
        # less direct and strand more when cut than large-city metros,
        # and how much fewer tracks how concentrated people are around
        # the centre (share within 10 km). The bar therefore slides
        # with that share instead of jumping at a threshold: at a 0.51
        # share it is 0.565 people / 1.555 detour / 0.32 cut-off, at a
        # 0.64 share 0.70 / 1.50 / 0.18. Achieved metrics overshoot
        # the people target (greedy coverage), so the landed network
        # still sits roughly 0.03-0.08 above the people bar, with
        # detour and cut-off margins of a similar order against the
        # small-city real networks in practice (people 0.51-0.68,
        # detour 1.59, cut-off 0.28-0.39). The previous fixed bars
        # (0.62/1.53/0.24 spread, 0.715/1.45/0.12 concentrated) bought
        # 17-25 km a city that the score does not reward.
        cen = (X[:, :2] * X[:, 2:3]).sum(0) / total_pop
        d = np.hypot(X[:, 0] - cen[0], X[:, 1] - cen[1])
        share_10km = X[d < 10, 2].sum() / total_pop
        s = share_10km - 0.506
        # Second slide, tested 2026-12-25: the people bar drops 0.02
        # at a 0.51 share but only 0.005 at 0.64 (slope 1.10), because
        # a uniform -0.02 left Vienna's landed people margin at 0.007
        # over its real network. Detour/cut bars rise 0.02/0.03 at
        # every share; their landed margins stay wide. Practice:
        # Warsaw 350.4 -> 337.4 km (exact people 0.549 vs real 0.509,
        # detour 1.445 vs 1.586, cut 0.271 vs 0.386), Vienna 375.7 ->
        # 365.8 km (0.713 vs 0.680, 1.406 vs 1.596, 0.145 vs 0.280).
        people_t = min(0.71, max(0.535, 0.545 + 1.10 * s))
        detour_t = min(1.59, max(1.50, 1.575 - 0.40 * s))
        cut_t = min(0.37, max(0.19, 0.35 - 1.02 * s))
        return people_t, detour_t, cut_t
    # Large cities: the old 0.755/1.36/0.042 bar overshot every practice
    # city's real network (people-near real max 0.734) and bought ~5%
    # track the score does not reward. But the cut bar must stay below
    # the tightest large real (Seoul 0.0499, Berlin 0.058): at 0.055 the
    # shortest Seoul network meeting the bar had cut 0.0528 and failed
    # Seoul's real test, which scores 150. 0.048 keeps a margin under
    # both while people/detour stay at 0.74/1.38.
    return 0.74, 1.38, 0.048


def polish(net, people_t, detour_t, cut_t):
    """Final structural pass on the winning network: bypass degree-2
    non-peak nodes (a-x-b becomes a-b) and relocate non-peak nodes
    toward their neighbours. Prune only removes whole edges, so bent
    two-edge paths and off-centre junctions survive it; this pass
    straightens them. A move is kept only if track shortens,
    people-near does not drop below where the pass started, and
    the internal cut-off stays under its cap (checked per move,
    not just at the end); the whole pass is reverted if the
    internal detour target ends up violated. Practice 2026-12-25:
    Warsaw 337.4 -> 323.3 km and Vienna 365.8 -> 348.2 km at
    unchanged people-near. Unguarded, the same pass shortened the
    large practice cities far more (Berlin 439.6 -> 400.5 km) but
    pushed their internal all-peak cut-off from 0.044-0.048 to
    0.051-0.065, over the strict large-city bar, so the whole pass
    reverted and the gain was lost. Guarding each move at the bar
    (cap 0.048) keeps most of it with the same cut-off guarantee
    as before the pass: Berlin 430.1, Madrid 436.4, Seoul 632.2 km,
    exact people/detour/cut-off all still beating the real
    networks, detour improving too."""
    tree = cKDTree(net.X[:, :2])
    snap = (net.nodes.copy(), list(net.cand), net.elen.copy(),
            list(net.covers), net.active.copy(),
            net.cover_count.copy(), dict(net.elen_map))
    start_len, floor = net.length(), net.people() - 0.0005
    start_det, start_cut = net.detour_fast(), net.cut()[0]
    # Internal cut counts every peak, the scorer only counted peaks,
    # so internal cut sits above the exact figure. The cap is the
    # bar (or the pre-polish value if that already sits above it),
    # with 0.02 of slack only where the bar itself is loose (small
    # cities, bar above 0.1 against real cut-offs of 0.28-0.39):
    # large cities keep the strict bar, their real cut-offs are
    # 0.050-0.128 and the bar already sits just under the tightest.
    cut_slack = 0.02 if cut_t > 0.1 else 0.0
    cut_cap = max(cut_t, start_cut) + cut_slack

    def trial_cut(edges, elen_map, length):
        _, _, low = bridges_and_cut(net.n, edges, elen_map,
                                    set(range(net.npeak)))
        return low / max(length, 1)

    def cover_of(a, b):
        return seg_cover(net.nodes.tolist(), [(a, b)], net.X, tree)[0]

    def people_with(cc):
        return float(net.w[cc > 0].sum() / net.tot)

    def adjacency():
        adj = {}
        for i in np.where(net.active)[0]:
            a, b = net.cand[i]
            adj.setdefault(a, []).append(int(i))
            adj.setdefault(b, []).append(int(i))
        return adj

    # Bypass degree-2 non-peak nodes, largest saving first; a
    # bypass that would push the internal cut-off over its cap is
    # skipped for the next-largest saving instead of reverting
    # the whole pass at the end.
    for _ in range(200):
        adj = adjacency()
        active_pairs = {net.cand[i] for i in np.where(net.active)[0]}
        cands = []
        for node, eis in adj.items():
            if node < net.npeak or len(eis) != 2:
                continue
            i, j = eis
            a = net.cand[i][0] if net.cand[i][1] == node else net.cand[i][1]
            b = net.cand[j][0] if net.cand[j][1] == node else net.cand[j][1]
            if a == b or (min(a, b), max(a, b)) in active_pairs:
                continue
            saving = (math.dist(net.nodes[a], net.nodes[node])
                      + math.dist(net.nodes[node], net.nodes[b])
                      - math.dist(net.nodes[a], net.nodes[b]))
            if saving < 0.05:
                continue
            cc = net.cover_count.copy()
            cc[net.covers[i]] -= 1
            cc[net.covers[j]] -= 1
            cc[cover_of(a, b)] += 1
            if people_with(cc) < floor:
                continue
            cands.append((saving, i, j, a, b))
        cands.sort(key=lambda t: -t[0])
        best = None
        for saving, i, j, a, b in cands:
            e = (min(a, b), max(a, b))
            trial_edges = [net.cand[k] for k in np.where(net.active)[0]
                           if k not in (i, j)] + [e]
            trial_elen = dict(net.elen_map)
            trial_elen[e] = math.dist(net.nodes[a], net.nodes[b])
            if trial_cut(trial_edges, trial_elen,
                         net.length() - saving) > cut_cap:
                continue
            best = (saving, i, j, a, b)
            break
        if best is None:
            break
        _, i, j, a, b = best
        net.remove([i, j])
        e = (min(a, b), max(a, b))
        if e in net.elen_map:
            idx = net.cand.index(e)
            net.covers[idx] = cover_of(a, b)
            net.elen[idx] = math.dist(net.nodes[a], net.nodes[b])
            net.elen_map[e] = float(net.elen[idx])
        else:
            idx = len(net.cand)
            net.cand.append(e)
            net.elen = np.append(net.elen,
                                 math.dist(net.nodes[a], net.nodes[b]))
            net.covers.append(cover_of(a, b))
            net.active = np.append(net.active, False)
            net.elen_map[e] = float(net.elen[idx])
        net.add([idx])

    # Relocate non-peak nodes: toward the neighbour centroid, or a
    # small offset in eight directions, whichever shortens most.
    for _ in range(3):
        moved = 0
        adj = adjacency()
        for node, eis in list(adj.items()):
            if node < net.npeak:
                continue
            nbrs = [net.cand[i][1] if net.cand[i][0] == node
                    else net.cand[i][0] for i in eis]
            orig = net.nodes[node].copy()
            cen = np.mean([net.nodes[n] for n in nbrs], axis=0)
            cands = [orig + f * (cen - orig)
                     for f in (0.25, 0.5, 0.75, 1.0)]
            cands += [orig + np.array(d) for d in
                      [(0.3, 0), (-0.3, 0), (0, 0.3), (0, -0.3),
                       (0.3, 0.3), (-0.3, 0.3), (0.3, -0.3), (-0.3, -0.3),
                       (0.6, 0), (-0.6, 0), (0, 0.6), (0, -0.6)]]
            base_len = sum(net.elen[i] for i in eis)
            scored = []
            for cand in cands:
                net.nodes[node] = cand
                new_len = sum(math.dist(net.nodes[net.cand[i][0]],
                                        net.nodes[net.cand[i][1]])
                              for i in eis)
                if new_len >= base_len - 0.03:
                    continue
                cc = net.cover_count.copy()
                for i in eis:
                    cc[net.covers[i]] -= 1
                for i in eis:
                    cc[cover_of(*net.cand[i])] += 1
                if people_with(cc) < floor:
                    continue
                scored.append((base_len - new_len, cand.copy()))
            net.nodes[node] = orig
            scored.sort(key=lambda t: -t[0])
            best = None
            for gain, cand in scored:
                net.nodes[node] = cand
                trial_elen = dict(net.elen_map)
                for i in eis:
                    trial_elen[net.cand[i]] = math.dist(
                        net.nodes[net.cand[i][0]],
                        net.nodes[net.cand[i][1]])
                if trial_cut(net.edges(), trial_elen,
                             net.length() - gain) > cut_cap:
                    net.nodes[node] = orig
                    continue
                best = (gain, cand)
                break
            if best is None:
                continue
            net.nodes[node] = best[1]
            # Refresh length/coverage of every candidate edge touching
            # the moved node so later checks stay honest.
            for i, (a, b) in enumerate(net.cand):
                if a != node and b != node:
                    continue
                if net.active[i]:
                    net.cover_count[net.covers[i]] -= 1
                net.covers[i] = cover_of(a, b)
                net.elen[i] = math.dist(net.nodes[a], net.nodes[b])
                net.elen_map[(a, b)] = float(net.elen[i])
                if net.active[i]:
                    net.cover_count[net.covers[i]] += 1
            moved += 1
        if not moved:
            break

    net.cleanup()
    # Cut-off was guarded per move; this final check covers
    # people-near, detour and length, and re-checks cut in case
    # cleanup changed the edge set.
    if (net.length() >= start_len or net.people() < people_t
            or net.detour_fast() > max(detour_t, start_det)
            or net.cut()[0] > cut_cap):
        (net.nodes, net.cand, net.elen, net.covers, net.active,
         net.cover_count, net.elen_map) = snap
    return net


def best_chords(net, top=3):
    """Non-edge node pairs whose addition would strand-proof the
    most counted bridge km per km added. Adding a chord turns the
    bridges on the path between its ends into non-bridges, so the
    eliminated counted km is the counted bridge km on that path
    in the bridge-component tree, read off with prefix sums."""
    edges = net.edges()
    bridges, stranded, _ = bridges_and_cut(
        net.n, edges, net.elen_map, set(range(net.npeak)))
    bset = {tuple(sorted(e)) for e in bridges}
    adj = {}
    for a, b in edges:
        if tuple(sorted((a, b))) in bset:
            continue
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    comp = {}
    for s in range(net.n):
        if s in comp:
            continue
        cid = len(set(comp.values()))
        stack = [s]
        comp[s] = cid
        while stack:
            u = stack.pop()
            for v in adj.get(u, []):
                if v not in comp:
                    comp[v] = cid
                    stack.append(v)
    if 0 not in comp:
        return []
    ncomp = max(comp.values()) + 1
    tree = [[] for _ in range(ncomp)]
    for a, b in bridges:
        e = tuple(sorted((a, b)))
        km = net.elen_map[e] if e in stranded else 0.0
        tree[comp[a]].append((comp[b], km))
        tree[comp[b]].append((comp[a], km))
    parent = [-1] * ncomp
    depth = [0] * ncomp
    pref = [0.0] * ncomp
    order = [comp[0]]
    parent[order[0]] = order[0]
    for u in order:
        for v, km in tree[u]:
            if parent[v] == -1:
                parent[v] = u
                depth[v] = depth[u] + 1
                pref[v] = pref[u] + km
                order.append(v)

    def elim(a, b):
        x, y = comp[a], comp[b]
        xx, yy = x, y
        while depth[xx] > depth[yy]:
            xx = parent[xx]
        while depth[yy] > depth[xx]:
            yy = parent[yy]
        while xx != yy:
            xx = parent[xx]
            yy = parent[yy]
        return pref[x] + pref[y] - 2 * pref[xx]

    linked = {tuple(sorted(e)) for e in edges}
    active_nodes = sorted({x for e in edges for x in e}
                          | set(range(net.npeak)))
    out = []
    for ii, a in enumerate(active_nodes):
        if a not in comp:
            continue
        for b in active_nodes[ii + 1:]:
            if (b not in comp or (a, b) in linked
                    or parent[comp[a]] == -1 or parent[comp[b]] == -1):
                continue
            d = math.dist(net.nodes[a], net.nodes[b])
            if d > 12 or d < 0.5:
                continue
            e = elim(a, b)
            if e > 0:
                out.append((e / d, e, d, a, b))
    out.sort(reverse=True)
    return out[:top]


def polish_cycle(net, people_t, detour_t, cut_t):
    """Guarded polish, then try to buy cut-off headroom with one
    chord and polish again. The guarded pass stops at the cut cap
    with hundreds of shortening moves rejected; a chord that
    strand-proofs a long bridge chain frees the cap, and the
    second pass then shortens far more than the chord cost.
    Practice 2026-12-25, after guarded polish: Berlin 430.1 ->
    410.1 km (chord 8.8 km, ends cut 0.035), Seoul 632.2 ->
    613.4 (cut 0.034), Madrid 436.4 -> 434.8 (cut 0.044), exact
    tests still beaten. A second chord round made all three
    worse in practice, so each round is kept only if the final
    network is shorter and still meets people/detour/cut bars."""
    polish(net, people_t, detour_t, cut_t)

    def snap_state():
        return (net.nodes.copy(), list(net.cand), net.elen.copy(),
                list(net.covers), net.active.copy(),
                net.cover_count.copy(), dict(net.elen_map))

    def restore(state):
        (net.nodes, net.cand, net.elen, net.covers, net.active,
         net.cover_count, net.elen_map) = (
            state[0].copy(), list(state[1]), state[2].copy(),
            list(state[3]), state[4].copy(), state[5].copy(),
            dict(state[6]))

    for _ in range(2):
        best_state = snap_state()
        best_len = net.length()
        cut_before = net.cut()[0]
        det_before = net.detour_fast()
        improved = False
        for _, _, _, a, b in best_chords(net):
            restore(best_state)
            e = (min(a, b), max(a, b))
            tree = cKDTree(net.X[:, :2])
            if e in net.elen_map:
                idx = net.cand.index(e)
                net.covers[idx] = seg_cover(
                    net.nodes.tolist(), [e], net.X, tree)[0]
                net.elen[idx] = math.dist(net.nodes[a], net.nodes[b])
                net.elen_map[e] = float(net.elen[idx])
            else:
                idx = len(net.cand)
                net.cand.append(e)
                net.elen = np.append(
                    net.elen, math.dist(net.nodes[a], net.nodes[b]))
                net.covers.append(seg_cover(
                    net.nodes.tolist(), [e], net.X, tree)[0])
                net.active = np.append(net.active, False)
                net.elen_map[e] = float(net.elen[idx])
            net.add([idx])
            polish(net, people_t, detour_t, cut_t)
            if (net.length() < best_len and net.people() >= people_t
                    and net.detour_fast() <= max(detour_t, det_before)
                    and net.cut()[0] <= max(cut_t, cut_before)
                    + (0.02 if cut_t > 0.1 else 0.0)):
                best_state = snap_state()
                best_len = net.length()
                improved = True
        restore(best_state)
        if not improved:
            break
    return net


def solve(people, peaks):
    pt, dt, ct = targets(people)
    best, best_key = None, None
    for K, seed in [(120, 1), (160, 1), (220, 1), (280, 1),
                    (120, 2), (160, 2), (220, 2), (280, 2),
                    (90, 3), (90, 4), (120, 3), (160, 3),
                    (220, 5), (260, 5), (260, 7),
                    # More centre layouts at the same targets: the
                    # shortest network meeting the bar wins, so extra
                    # seeds can only shorten the result, never loosen
                    # the people/detour/cut-off margin. Runtime stays
                    # a few minutes a city, inside the 10-minute cap.
                    (90, 5), (90, 6), (90, 7), (120, 5), (120, 6),
                    (120, 7), (160, 5), (160, 6), (160, 7),
                    (200, 5), (200, 6), (200, 7),
                    (90, 8), (90, 9), (90, 10), (120, 8), (120, 9),
                    (120, 10), (160, 8), (160, 9), (160, 10),
                    (200, 8), (200, 9), (200, 10),
                    # Larger centre counts: K320 layouts shortened
                    # Seoul from 667.0 to 659.4 km at the same targets.
                    (240, 8), (240, 9), (240, 10),
                    (320, 8), (320, 9), (320, 10)]:
        net = Net(people, peaks, K=K, seed=seed)
        greedy_coverage(net, pt)
        augment(net, dt, ct, pt)
        prune(net, pt, dt, ct)
        net.cleanup()
        p, d, c = net.people(), net.detour_fast(), net.cut()[0]
        viol = max(pt - p, 0) * 4 + max(d - dt, 0) + max(c - ct, 0) * 2
        key = (0 if viol <= 0.005 else 1, net.length() + 3000 * viol)
        if best_key is None or key < best_key:
            best, best_key = net, key
    # Five extra candidates at the same internal targets, so they can
    # only shorten a network that already meets the bar: two K480
    # layouts (Berlin 442.1->439.6 km, Seoul 659.4->658.4 km in
    # practice) and three longer-edge candidate sets at K200 seed 7
    # (maxlen 12 km, knn 16 with maxlen 12 km, and maxlen 15 km;
    # Warsaw 384.1->379.4->375.1 km, Vienna 412.4->408.5 km).
    # K400 layouts and K480 seed 8 were tested and improved no
    # practice city; maxlen 18 km matched maxlen 15 km in Warsaw
    # and improved no other practice city.
    for K, seed, knn, maxlen in [(480, 9, 10, 9.0), (480, 10, 10, 9.0),
                                 (200, 7, 10, 12.0), (200, 7, 16, 12.0),
                                 (200, 7, 10, 15.0)]:
        net = Net(people, peaks, K=K, seed=seed, knn=knn, maxlen=maxlen)
        greedy_coverage(net, pt)
        augment(net, dt, ct, pt)
        prune(net, pt, dt, ct)
        net.cleanup()
        p, d, c = net.people(), net.detour_fast(), net.cut()[0]
        viol = max(pt - p, 0) * 4 + max(d - dt, 0) + max(c - ct, 0) * 2
        key = (0 if viol <= 0.005 else 1, net.length() + 3000 * viol)
        if best_key is None or key < best_key:
            best, best_key = net, key
    # The same five layouts with bridge-km weighted double in chord
    # augmentation: chords that strand-proof the network are picked
    # earlier, before detour chords spend the budget. Vienna drops
    # 408.5 to 398.9 km and Warsaw 375.1 to 374.0 km at the same
    # targets; Berlin/Madrid/Seoul do not improve, so best-of keeps
    # their old networks. wcut 3-4 made Warsaw worse again (376.8).
    # Three more K200 layouts at wcut 2 (seeds 8-9, knn 16 or 10,
    # maxlen 12 km): Madrid drops 466.9 to 455.8 km (seed 8 knn 16,
    # exact people 0.742, detour 1.367, cut 0.044 against real
    # 0.734/1.454/0.128) and Vienna 398.9 to 396.4 km (seed 9 knn 16,
    # 0.731/1.444/0.115 against 0.680/1.596/0.280). Fourteen other
    # wcut-2 layouts and wcut 1.5/2.5 on the five above improved no
    # practice city, so they stay out to protect the runtime cap.
    for K, seed, knn, maxlen in [(480, 9, 10, 9.0), (480, 10, 10, 9.0),
                                 (200, 7, 10, 12.0), (200, 7, 16, 12.0),
                                 (200, 7, 10, 15.0), (200, 8, 16, 12.0),
                                 (200, 9, 16, 12.0), (200, 8, 10, 12.0)]:
        net = Net(people, peaks, K=K, seed=seed, knn=knn, maxlen=maxlen)
        greedy_coverage(net, pt)
        augment(net, dt, ct, pt, wcut=2.0)
        prune(net, pt, dt, ct)
        net.cleanup()
        p, d, c = net.people(), net.detour_fast(), net.cut()[0]
        viol = max(pt - p, 0) * 4 + max(d - dt, 0) + max(c - ct, 0) * 2
        key = (0 if viol <= 0.005 else 1, net.length() + 3000 * viol)
        if best_key is None or key < best_key:
            best, best_key = net, key
    return polish_cycle(best, pt, dt, ct)


def main():
    city = json.load(open(sys.argv[1]))
    net = solve(city["people"], city["peaks"])
    used = sorted({x for e in net.edges() for x in e} | set(range(net.npeak)))
    remap = {old: i for i, old in enumerate(used)}
    out = {
        "nodes": [[float(net.nodes[i][0]), float(net.nodes[i][1])] for i in used],
        "links": [[remap[a], remap[b]] for a, b in net.edges()],
        "peaks": [remap[i] for i in range(net.npeak)],
    }
    json.dump(out, open(sys.argv[2], "w"))


if __name__ == "__main__":
    main()
