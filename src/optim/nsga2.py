from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class DecisionSpace:
    lower: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.05, 40.0, 0.10, 0.50]))
    upper: np.ndarray = field(default_factory=lambda: np.array([30.0, 0.50, 95.0, 0.50, 0.90]))
    integer: Tuple[bool, ...] = (True, False, True, False, False)
    names: Tuple[str, ...] = ("k_dense", "r_roi", "q_jpeg", "tau_1", "tau_2")

    @property
    def n_dim(self) -> int:
        return len(self.lower)

    def repair(self, x: np.ndarray) -> np.ndarray:
        y = np.clip(x, self.lower, self.upper).copy()
        for i, is_int in enumerate(self.integer):
            if is_int:
                y[i] = float(int(round(y[i])))
        if y[3] >= y[4]:
            mid = 0.5 * (y[3] + y[4])
            eps = 0.02
            y[3] = max(self.lower[3], mid - eps)
            y[4] = min(self.upper[4], mid + eps)
            if y[3] >= y[4]:
                y[3] = self.lower[3]
                y[4] = self.upper[4]
        return y

    def latin_hypercube(self, n: int, rng: np.random.Generator) -> np.ndarray:
        d = self.n_dim
        u = (rng.uniform(0, 1, size=(n, d)) + np.arange(n)[:, None]) / n
        for j in range(d):
            rng.shuffle(u[:, j])
        scaled = self.lower + u * (self.upper - self.lower)
        return np.stack([self.repair(row) for row in scaled])


def _dominates(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.all(a <= b) and np.any(a < b))


def fast_non_dominated_sort(F: np.ndarray) -> List[np.ndarray]:
    n = F.shape[0]
    S: List[List[int]] = [[] for _ in range(n)]
    dom_count = np.zeros(n, dtype=int)
    rank = np.full(n, -1, dtype=int)
    fronts: List[List[int]] = [[]]

    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if _dominates(F[p], F[q]):
                S[p].append(q)
            elif _dominates(F[q], F[p]):
                dom_count[p] += 1
        if dom_count[p] == 0:
            rank[p] = 0
            fronts[0].append(p)

    i = 0
    while fronts[i]:
        nxt: List[int] = []
        for p in fronts[i]:
            for q in S[p]:
                dom_count[q] -= 1
                if dom_count[q] == 0:
                    rank[q] = i + 1
                    nxt.append(q)
        i += 1
        fronts.append(nxt)

    return [np.array(f, dtype=int) for f in fronts if len(f) > 0]


def crowding_distance(F: np.ndarray, front: np.ndarray) -> np.ndarray:
    m = F.shape[1]
    n = len(front)
    if n <= 2:
        return np.full(n, np.inf)
    d = np.zeros(n, dtype=float)
    for k in range(m):
        order = np.argsort(F[front, k])
        d[order[0]] = np.inf
        d[order[-1]] = np.inf
        f_max = F[front, k].max()
        f_min = F[front, k].min()
        if f_max - f_min < 1e-12:
            continue
        for i in range(1, n - 1):
            prev_idx = order[i - 1]
            next_idx = order[i + 1]
            d[order[i]] += (F[front[next_idx], k] - F[front[prev_idx], k]) / (f_max - f_min)
    return d


def sbx_crossover(
    p1: np.ndarray,
    p2: np.ndarray,
    space: DecisionSpace,
    eta_c: float,
    rng: np.random.Generator,
    prob: float = 0.9,
) -> Tuple[np.ndarray, np.ndarray]:
    c1, c2 = p1.copy(), p2.copy()
    if rng.uniform() > prob:
        return space.repair(c1), space.repair(c2)
    for i in range(space.n_dim):
        if abs(p1[i] - p2[i]) < 1e-12:
            continue
        x1, x2 = min(p1[i], p2[i]), max(p1[i], p2[i])
        lo, hi = space.lower[i], space.upper[i]
        rand = rng.uniform()

        beta = 1.0 + (2.0 * (x1 - lo) / (x2 - x1))
        alpha = 2.0 - beta ** -(eta_c + 1)
        if rand <= 1.0 / alpha:
            beta_q = (rand * alpha) ** (1.0 / (eta_c + 1))
        else:
            beta_q = (1.0 / (2.0 - rand * alpha)) ** (1.0 / (eta_c + 1))
        c1[i] = 0.5 * ((x1 + x2) - beta_q * (x2 - x1))

        beta = 1.0 + (2.0 * (hi - x2) / (x2 - x1))
        alpha = 2.0 - beta ** -(eta_c + 1)
        if rand <= 1.0 / alpha:
            beta_q = (rand * alpha) ** (1.0 / (eta_c + 1))
        else:
            beta_q = (1.0 / (2.0 - rand * alpha)) ** (1.0 / (eta_c + 1))
        c2[i] = 0.5 * ((x1 + x2) + beta_q * (x2 - x1))

        if rng.uniform() < 0.5:
            c1[i], c2[i] = c2[i], c1[i]

    return space.repair(c1), space.repair(c2)


def polynomial_mutation(
    x: np.ndarray,
    space: DecisionSpace,
    eta_m: float,
    rng: np.random.Generator,
    prob: Optional[float] = None,
) -> np.ndarray:
    y = x.copy()
    p_per_var = prob if prob is not None else 1.0 / space.n_dim
    for i in range(space.n_dim):
        if rng.uniform() > p_per_var:
            continue
        lo, hi = space.lower[i], space.upper[i]
        if hi - lo < 1e-12:
            continue
        delta1 = (y[i] - lo) / (hi - lo)
        delta2 = (hi - y[i]) / (hi - lo)
        rand = rng.uniform()
        mut_pow = 1.0 / (eta_m + 1.0)
        if rand < 0.5:
            xy = 1.0 - delta1
            val = 2.0 * rand + (1.0 - 2.0 * rand) * xy ** (eta_m + 1.0)
            delta_q = val ** mut_pow - 1.0
        else:
            xy = 1.0 - delta2
            val = 2.0 * (1.0 - rand) + (2.0 * rand - 1.0) * xy ** (eta_m + 1.0)
            delta_q = 1.0 - val ** mut_pow
        y[i] = y[i] + delta_q * (hi - lo)
    return space.repair(y)


def binary_tournament(rank: np.ndarray, crowd: np.ndarray, rng: np.random.Generator) -> int:
    n = len(rank)
    i, j = int(rng.integers(0, n)), int(rng.integers(0, n))
    if rank[i] < rank[j]:
        return i
    if rank[j] < rank[i]:
        return j
    return i if crowd[i] > crowd[j] else j


def hypervolume_2d(F: np.ndarray, ref: Sequence[float] = (1.0, 1.0)) -> float:
    if F.size == 0:
        return 0.0
    pts = F[(F[:, 0] < ref[0]) & (F[:, 1] < ref[1])]
    if pts.size == 0:
        return 0.0
    pts = pts[np.argsort(pts[:, 0])]
    hv = 0.0
    prev_x = ref[0]
    cur_min_y = ref[1]
    for x, y in pts[::-1]:
        if y < cur_min_y:
            hv += (prev_x - x) * (cur_min_y - y)
            cur_min_y = y
            prev_x = x
    return float(hv)


ObjFn = Callable[[np.ndarray], Tuple[float, float]]


@dataclass
class NSGA2Config:
    population: int = 100
    generations: int = 200
    eta_c: float = 20.0
    eta_m: float = 20.0
    crossover_prob: float = 0.9
    mutation_prob_per_var: Optional[float] = None
    hv_reference: Tuple[float, float] = (1.0, 1.0)


@dataclass
class NSGA2Result:
    final_X: np.ndarray
    final_F: np.ndarray
    raw_F: np.ndarray
    front_indices: np.ndarray
    hv_history: np.ndarray
    space: DecisionSpace


def run_nsga2(
    objective: ObjFn,
    space: Optional[DecisionSpace] = None,
    config: Optional[NSGA2Config] = None,
    seed: int = 0,
    latency_scale: float = 1500.0,
    verbose: bool = False,
) -> NSGA2Result:
    space = space or DecisionSpace()
    config = config or NSGA2Config()
    rng = np.random.default_rng(seed)

    def _evaluate(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        raw = np.zeros((len(X), 2), dtype=float)
        norm = np.zeros((len(X), 2), dtype=float)
        for i, x in enumerate(X):
            miou, lat = objective(x)
            raw[i] = (miou, lat)
            norm[i, 0] = 1.0 - float(np.clip(miou, 0.0, 1.0))
            norm[i, 1] = float(np.clip(lat / latency_scale, 0.0, 1.0))
        return raw, norm

    P = space.latin_hypercube(config.population, rng)
    raw_P, F_P = _evaluate(P)

    hv_history = [hypervolume_2d(F_P, config.hv_reference)]
    if verbose:
        print(f"gen 000 | HV = {hv_history[-1]:.4f}")

    for gen in range(1, config.generations + 1):
        fronts = fast_non_dominated_sort(F_P)
        rank = np.zeros(config.population, dtype=int)
        crowd = np.zeros(config.population, dtype=float)
        for r, fr in enumerate(fronts):
            rank[fr] = r
            crowd[fr] = crowding_distance(F_P, fr)

        Q = np.empty_like(P)
        for i in range(0, config.population, 2):
            a = binary_tournament(rank, crowd, rng)
            b = binary_tournament(rank, crowd, rng)
            c1, c2 = sbx_crossover(P[a], P[b], space, config.eta_c, rng, config.crossover_prob)
            c1 = polynomial_mutation(c1, space, config.eta_m, rng, config.mutation_prob_per_var)
            c2 = polynomial_mutation(c2, space, config.eta_m, rng, config.mutation_prob_per_var)
            Q[i] = c1
            if i + 1 < config.population:
                Q[i + 1] = c2

        raw_Q, F_Q = _evaluate(Q)

        R = np.concatenate([P, Q], axis=0)
        raw_R = np.concatenate([raw_P, raw_Q], axis=0)
        F_R = np.concatenate([F_P, F_Q], axis=0)

        fronts = fast_non_dominated_sort(F_R)
        selected: List[int] = []
        for fr in fronts:
            if len(selected) + len(fr) <= config.population:
                selected.extend(fr.tolist())
            else:
                cd = crowding_distance(F_R, fr)
                order = np.argsort(-cd)
                remaining = config.population - len(selected)
                selected.extend(fr[order[:remaining]].tolist())
                break
        sel = np.array(selected, dtype=int)
        P = R[sel].copy()
        raw_P = raw_R[sel].copy()
        F_P = F_R[sel].copy()

        hv_history.append(hypervolume_2d(F_P, config.hv_reference))
        if verbose and (gen % 10 == 0 or gen == config.generations):
            print(f"gen {gen:03d} | HV = {hv_history[-1]:.4f}")

    fronts = fast_non_dominated_sort(F_P)
    return NSGA2Result(
        final_X=P,
        final_F=F_P,
        raw_F=raw_P,
        front_indices=fronts[0] if fronts else np.arange(config.population),
        hv_history=np.asarray(hv_history),
        space=space,
    )
