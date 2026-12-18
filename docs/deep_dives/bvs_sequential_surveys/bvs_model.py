"""Functions of the original implementation used by the deep dive, copied verbatim.

The model, its prior draws, the likelihood of the local answers and resample-move come
from the original implementation of the method; the Dynestyx model and the filter calls
from its Dynestyx implementation, as validated. Nothing here is new: each function is
an exact copy (the only edit is a removed import that the copy no longer needs), and
a separate check compares every function with the original.
"""
from __future__ import annotations

from itertools import permutations, product

import dynestyx as dsx
import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
from dynestyx import DynamicalModel
from dynestyx.inference.integrations.utils import WeightedParticles
from jax.scipy.special import ndtr, ndtri
from jax.scipy.stats import norm as jnorm
from numpyro.distributions import constraints
from scipy.stats import norm

jax.config.update("jax_enable_x64", True)

PREDICTORS = ('female', 'under_30', 'high_education', 'recycles', 'env_worry')
REGION = {'AT': 'western',
 'CH': 'western',
 'DE': 'western',
 'DK': 'nordic',
 'ES': 'southern',
 'FI': 'nordic',
 'FR': 'western',
 'HR': 'central_eastern',
 'HU': 'central_eastern',
 'IS': 'nordic',
 'IT': 'southern',
 'LT': 'central_eastern',
 'NO': 'nordic',
 'SE': 'nordic',
 'SI': 'central_eastern',
 'SK': 'central_eastern'}
ARITY = np.array([2, 2, 2, 2, 5])
CELLS = np.array(list(product(*[range(r) for r in ARITY])))           # 80 x 5 category codes
XCELL = np.column_stack([CELLS[:, :4], (CELLS[:, 4] - 2) / 2.0]).astype(float)
WORRY_ON = XCELL[:, 4] > 0                                            # V15 in {4, 5}, as segments()

STATE_NAMES = ['draw', 'beta_1', 'beta_2', 'beta_3', 'beta_4', 'beta_5', 'z_a', 'z_eta_1', 'z_eta_2', 'z_eta_3', 'z_eta_4',
 'z_eta_5', 'z_delta', 'p0']
N_CELLS = 80           # 80
CLIP = 1e-12                            # as validate_issp._log_lik
NEWTON_STEPS = 40                       # as validate_issp._calibrated


# ---------------------------------------------------------------- original implementation
def cell_index(x: np.ndarray) -> np.ndarray:
    cat = np.column_stack([x[:, :4], np.round(x[:, 4] * 2 + 2)]).astype(int)
    return np.ravel_multi_index(cat.T, ARITY)


def hyper(beta, se, share, keep_c, pairs_of_outcomes):
    """Attenuation, coefficient transport SD and level SD over country pairs in keep_c
    and the given (target outcome, source outcome) pairs."""
    slopes, excess = [], []
    for a, b in permutations(keep_c, 2):
        xa = np.concatenate([beta[a, os_] for _, os_ in pairs_of_outcomes])
        xb = np.concatenate([beta[b, ot] for ot, _ in pairs_of_outcomes])
        sa = np.concatenate([se[a, os_] for _, os_ in pairs_of_outcomes])
        sb = np.concatenate([se[b, ot] for ot, _ in pairs_of_outcomes])
        ok = ~(np.isnan(xa) | np.isnan(xb))
        if ok.sum() < 3:
            continue
        xa, xb, sa, sb = xa[ok], xb[ok], sa[ok], sb[ok]
        s = float(xb @ xa / (xa @ xa))
        slopes.append(s)
        excess.append((xb - s * xa).var(ddof=1) - np.mean(sb**2 + s**2 * sa**2))
    outs = sorted({ot for ot, _ in pairs_of_outcomes})
    z = norm.ppf(np.clip(share[np.ix_(keep_c, outs)], 0.005, 0.995))
    d = z[:, None, :] - z[None, :, :]
    m = ~np.eye(len(keep_c), dtype=bool)[:, :, None] & ~np.isnan(d)
    return {"a_mean": float(np.mean(slopes)), "a_sd": float(np.std(slopes, ddof=1)),
            "tau_beta": float(np.sqrt(max(0.0, np.mean(excess)))),
            "tau_level": float(np.sqrt(np.mean(d[m] ** 2)))}


def hyper_for(beta, se, share, countries, t, k, kind):
    keep_c = [i for i, c in enumerate(countries) if REGION[c] != REGION[countries[t]]] if t is not None \
        else list(range(len(countries)))
    no = beta.shape[1]
    others = [o for o in range(no) if o != k]
    if kind == "same":
        pairs = [(o, o) for o in others]
    else:
        pairs = [(o1, o2) for o1 in others for o2 in others if o1 != o2]
    return hyper(beta, se, share, keep_c, pairs)


def _noise(rng, size, t_df):
    """Standard normal, or Student-t rescaled to unit variance (heavier tails)."""
    if t_df is None:
        return rng.standard_normal(size)
    return rng.standard_t(t_df, size) * np.sqrt((t_df - 2) / t_df)


def _calibrated(pis, b, p0, delta):
    """P(Y=1 | cell) with the intercept calibrated to p0 on the cell probabilities."""
    lin = b @ XCELL.T                                                  # D x 80
    c = norm.ppf(p0) - (pis * lin).sum(1)
    for _ in range(40):
        eta = c[:, None] + lin
        f = (pis * norm.cdf(eta)).sum(1) - p0
        c = c - np.clip(f / np.maximum((pis * norm.pdf(eta)).sum(1), 1e-12), -2, 2)
        if np.abs(f).max() < 1e-8:
            break
    return norm.cdf(c[:, None] + delta + lin)


def _table(lat, h, k):
    b = (h["a_mean"] + k * h["a_sd"] * lat["za"]) * lat["beta"] + k * h["tau_beta"] * lat["ze"]
    return _calibrated(lat["pis"], b, lat["p0"], k * h["tau_level"] * lat["zd"])


def predictive(pi: np.ndarray, src: dict, base: dict, h: dict, D: int, rng, ks=(1.0,), t_df=None):
    """D draws of P(Y=1 | cell) for each inflation k of the transport layer (same
    latent random numbers for every k), the cell probabilities and the latents."""
    lat = {"pis": pi[rng.integers(len(pi), size=D)],
           "beta": rng.normal(src["beta"], src["se"], size=(D, 5)),
           "za": rng.standard_normal((D, 1)), "ze": _noise(rng, (D, 5), t_df), "zd": _noise(rng, (D, 1), t_df),
           "p0": rng.beta(base["share"] * base["n"] + 0.5, (1 - base["share"]) * base["n"] + 0.5, size=D)}
    return {k: _table(lat, h, k) for k in ks}, lat["pis"], lat


def _log_prior(lat, src, base, t_df):
    from scipy.stats import beta as beta_d, t as t_d
    def lz(z):
        if t_df is None:
            return norm.logpdf(z).sum(1)
        sc = np.sqrt((t_df - 2) / t_df)
        return t_d.logpdf(z / sc, t_df).sum(1)
    return (norm.logpdf(lat["za"]).sum(1) + lz(lat["ze"]) + lz(lat["zd"])
            + norm.logpdf(lat["beta"], src["beta"], src["se"]).sum(1)
            + beta_d.logpdf(lat["p0"], base["share"] * base["n"] + 0.5, (1 - base["share"]) * base["n"] + 0.5))


def _log_lik(P, cidx, y):
    pl = np.clip(P[:, cidx], 1e-12, 1 - 1e-12)
    return (y * np.log(pl) + (1 - y) * np.log(1 - pl)).sum(1)


def resample_move(lat, wt, h, k, src, base, cidx, y, rng, t_df, M=1000, steps=6, return_latents=False):
    """Resample M particles by their weights, then move each with random-walk
    Metropolis steps that leave the posterior given the local data invariant
    (Gilks and Berzuini 2001). The cell probabilities of a particle are kept.
    With return_latents=True the moved latents are also returned (for filters that
    continue from them); the computation is the same."""
    idx = rng.choice(len(wt), M, p=wt)
    cur = {key: v[idx].copy() for key, v in lat.items()}
    P = _table(cur, h, k)
    lp = _log_prior(cur, src, base, t_df) + _log_lik(P, cidx, y)
    acc = 0.0
    for _ in range(steps):
        prop = dict(cur)
        for key in ("za", "ze", "zd"):
            prop[key] = cur[key] + 0.25 * rng.standard_normal(cur[key].shape)
        prop["beta"] = cur["beta"] + 0.25 * src["se"] * rng.standard_normal(cur["beta"].shape)
        lg = np.log(cur["p0"] / (1 - cur["p0"])) + 0.1 * rng.standard_normal(M)
        prop["p0"] = 1 / (1 + np.exp(-lg))
        Pp = _table(prop, h, k)
        # logit random walk on p0: Jacobian p(1-p)
        lpp = _log_prior(prop, src, base, t_df) + _log_lik(Pp, cidx, y)
        jac = np.log(prop["p0"] * (1 - prop["p0"])) - np.log(cur["p0"] * (1 - cur["p0"]))
        ok = np.log(rng.random(M)) < lpp - lp + jac
        acc += ok.mean() / steps
        for key in cur:
            cur[key] = np.where(ok.reshape((-1,) + (1,) * (cur[key].ndim - 1)), prop[key], cur[key])
        P = np.where(ok[:, None], Pp, P)
        lp = np.where(ok, lpp, lp)
    if return_latents:
        return P, cur["pis"], acc, cur
    return P, cur["pis"], acc


def quantities(P, pis) -> dict:
    out = {"level": (pis * P).sum(1)}
    for j, name in enumerate(PREDICTORS):
        on = WORRY_ON if name == "env_worry" else CELLS[:, j] == 1
        a = (pis[:, on] * P[:, on]).sum(1) / pis[:, on].sum(1)
        b = (pis[:, ~on] * P[:, ~on]).sum(1) / pis[:, ~on].sum(1)
        out[f"gap_{name}"] = a - b
    return out


def local_estimates(x, y) -> dict:
    """Local sample alone: shares and gaps with Agresti-Caffo intervals (one success
    and one failure added to each group), which hold their level in small groups."""
    def ac(yy):
        n1 = len(yy); pt = (yy.sum() + 1) / (n1 + 2)
        return (yy.mean() if n1 else np.nan), pt, pt * (1 - pt) / (n1 + 2)
    out = {}
    p, pt, v = ac(y)
    out["level"] = (p, pt - 1.96 * np.sqrt(v), pt + 1.96 * np.sqrt(v))
    for j, name in enumerate(PREDICTORS):
        on = x[:, j] > 0 if name == "env_worry" else x[:, j] == 1
        if on.sum() == 0 or (~on).sum() == 0:
            out[f"gap_{name}"] = (np.nan, np.nan, np.nan)
            continue
        p1, t1, v1 = ac(y[on]); p0, t0, v0 = ac(y[~on])
        h = 1.96 * np.sqrt(v1 + v0)
        out[f"gap_{name}"] = (p1 - p0, t1 - t0 - h, t1 - t0 + h)
    return out


def wquant(v, w, q):
    o = np.argsort(v); cw = np.cumsum(w[o]) / w.sum()
    return float(v[o][min(np.searchsorted(cw, q), len(v) - 1)])


# ---------------------------------------------------------------- Dynestyx implementation
def draw_index(pis: np.ndarray, pi: np.ndarray) -> np.ndarray:
    """Index of the network draw behind each row of lat['pis'] (exact row match)."""
    lookup = {row.tobytes(): i for i, row in enumerate(pi)}
    return np.array([lookup[row.tobytes()] for row in pis], dtype=np.int64)


def pack(lat: dict, pi: np.ndarray) -> np.ndarray:
    """validate_issp latents (dict of arrays over D draws) -> (D, 14) states."""
    idx = draw_index(lat["pis"], pi).astype(float)
    return np.column_stack([idx, lat["beta"], lat["za"], lat["ze"], lat["zd"], lat["p0"]])


def unpack(states: np.ndarray, pi: np.ndarray) -> dict:
    """(D, 14) states -> validate_issp latents, so that its functions apply unchanged."""
    s = np.asarray(states)
    idx = s[:, 0].astype(np.int64)
    assert np.array_equal(idx, s[:, 0]), "network index is not an exact integer"
    return {"pis": pi[idx], "beta": s[:, 1:6], "za": s[:, 6:7], "ze": s[:, 7:12],
            "zd": s[:, 12:13], "p0": s[:, 13]}


def calibrated_jax(pis, lin, p0, delta):
    """validate_issp._calibrated for one draw: Newton steps on the intercept, clipped
    at +/-2, until the population share equals p0. The original stops all draws
    together once every draw has converged (|f| < 1e-8); here each draw takes the
    full 40 steps, which changes c only below that tolerance."""
    c = ndtri(p0) - jnp.sum(pis * lin)

    def step(c, _):
        eta = c + lin
        f = jnp.sum(pis * ndtr(eta)) - p0
        g = jnp.maximum(jnp.sum(pis * jnorm.pdf(eta)), 1e-12)
        return c - jnp.clip(f / g, -2.0, 2.0), None

    c, _ = jax.lax.scan(step, c, None, length=NEWTON_STEPS)
    return ndtr(c + delta + lin)


def table_jax(x, pi, h: dict, k: float):
    """validate_issp._table for one state x (14,): P(Y = 1 | cell) for the 80 cells."""
    xcell = jnp.asarray(XCELL)
    idx = x[0].astype(jnp.int32)
    beta, za, ze, zd, p0 = x[1:6], x[6], x[7:12], x[12], x[13]
    b = (h["a_mean"] + k * h["a_sd"] * za) * beta + k * h["tau_beta"] * ze
    return calibrated_jax(pi[idx], xcell @ b, p0, k * h["tau_level"] * zd)


class CellCounts(dist.Distribution):
    """Counts y_c of Y = 1 among m_c unweighted respondents in each cell, with
    log density sum_c y_c log P_c + (m_c - y_c) log(1 - P_c): the Bernoulli
    likelihood of the respondents, as in validate_issp._log_lik."""

    arg_constraints = {"probs": constraints.unit_interval}
    support = constraints.real_vector
    pytree_data_fields = ("probs", "total")

    def __init__(self, probs, total, validate_args=None):
        self.probs = jnp.clip(probs, CLIP, 1 - CLIP)
        self.total = total
        super().__init__(batch_shape=jnp.shape(probs)[:-1], event_shape=jnp.shape(probs)[-1:],
                         validate_args=validate_args)

    def sample(self, key, sample_shape=()):
        return dist.Binomial(total_count=self.total, probs=self.probs).sample(key, sample_shape)

    def log_prob(self, value):
        return jnp.sum(value * jnp.log(self.probs) + (self.total - value) * jnp.log1p(-self.probs), -1)


class PriorDraws(dist.Distribution):
    """The prior of validate_issp.predictive (t_df = None) as a sampler of one 14-dim
    state per key. Only sampling is needed: the particle filter draws its initial
    particles from it and never evaluates its density."""

    arg_constraints: dict = {}
    support = constraints.real_vector
    pytree_data_fields = ("beta_mean", "beta_se", "a0", "b0")
    pytree_aux_fields = ("n_draws",)

    def __init__(self, n_draws: int, src: dict, base: dict, validate_args=None):
        self.n_draws = int(n_draws)
        self.beta_mean, self.beta_se = jnp.asarray(src["beta"]), jnp.asarray(src["se"])
        self.a0 = base["share"] * base["n"] + 0.5
        self.b0 = (1 - base["share"]) * base["n"] + 0.5
        super().__init__(batch_shape=(), event_shape=(14,), validate_args=validate_args)

    def sample(self, key, sample_shape=()):
        k1, k2, k3, k4 = jax.random.split(key, 4)
        shape = tuple(sample_shape)
        draw = jax.random.randint(k1, shape, 0, self.n_draws).astype(jnp.float64)
        beta = self.beta_mean + self.beta_se * jax.random.normal(k2, shape + (5,))
        z = jax.random.normal(k3, shape + (7,))                   # z_a, z_eta (5), z_delta
        p0 = jax.random.beta(k4, self.a0, self.b0, shape)
        return jnp.concatenate([draw[..., None], beta, z, p0[..., None]], -1)


def make_model(initial, pi: np.ndarray, h: dict, k: float) -> DynamicalModel:
    """Dynestyx model of the local update for one target, transport layer h and
    inflation k. `initial` is PriorDraws, or a (D, 14) array of given states (used
    by the checks to run the filter on exactly the draws of the original code)."""
    pi_j = jnp.asarray(pi)
    if not isinstance(initial, dist.Distribution):
        initial = WeightedParticles(jnp.asarray(initial), jnp.zeros(len(initial)))

    def observation_model(x, u, t):
        m = jnp.ones(N_CELLS) if u is None else u      # u is None when Dynestyx probes shapes
        return CellCounts(table_jax(x, pi_j, h, k), m)

    return DynamicalModel(
        initial_condition=initial,
        state_evolution=dsx.DeterministicStateEvolution(F=lambda x, u, t_now, t_next: x),
        observation_model=observation_model,
        control_dim=N_CELLS,
        observation_control_alignment="same_time",
    )


def cell_counts(cidx: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unweighted counts of Y = 1 and of respondents in each of the 80 cells."""
    return (np.bincount(cidx, weights=y, minlength=N_CELLS).astype(float),
            np.bincount(cidx, minlength=N_CELLS).astype(float))


def run_sis(model: DynamicalModel, batches: list, n_particles: int, seed: int):
    """Filter a list of (y_counts, m_counts) batches in one call; returns the
    particles (B, N, 14) and log weights (B, N) after each batch."""
    times = jnp.arange(1.0, len(batches) + 1.0)
    config = dsx.configs.PFConfig(n_particles=n_particles, ess_threshold_ratio=0.0,
                                  crn_seed=jax.random.PRNGKey(seed),
                                  record_filtered_particles=True, record_filtered_log_weights=True)
    with dsx.Filter(filter_config=config):
        post = dsx.condition("local", model, obs_times=times,
                             obs_values=jnp.asarray(np.stack([b[0] for b in batches])),
                             ctrl_times=times, ctrl_values=jnp.asarray(np.stack([b[1] for b in batches])))
    return np.asarray(post.states.particles), np.asarray(post.states.log_weights)


def run_online(model: DynamicalModel, batches: list, n_particles: int, seed: int):
    """The same filter, one batch per call: only the current filter state is kept."""
    from dynestyx.inference.integrations.cuthbert.discrete_filter import (
        build_cuthbert_filter,
        compute_cuthbert_filter_update,
    )
    config = dsx.configs.PFConfig(n_particles=n_particles, ess_threshold_ratio=0.0)
    filt, _ = build_cuthbert_filter(model, config, key=jax.random.PRNGKey(seed), want_parallel=False)
    state, key, out = None, jax.random.PRNGKey(seed + 1), []
    for i, (yc, mc) in enumerate(batches):
        key, sub = jax.random.split(key)
        state = compute_cuthbert_filter_update(model, filt, state, sub, y=jnp.asarray(yc), u=jnp.asarray(mc),
                                               t=jnp.asarray(i + 1.0), t_prev=jnp.asarray(float(i)))
        out.append((np.asarray(state.particles), np.asarray(state.log_weights)))
    return out


def normalised(log_w: np.ndarray) -> np.ndarray:
    w = np.exp(log_w - log_w.max())
    return w / w.sum()


def ess(log_w: np.ndarray) -> float:
    w = normalised(log_w)
    return float(1.0 / np.sum(w**2))


def expand_counts(yc: np.ndarray, mc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(cell, answer) pairs with the given counts per cell. The likelihood of
    resample_move depends on the data only through these counts, so the respondents
    themselves need not be stored; but every move still evaluates the likelihood of
    all accumulated pairs, so its cost grows with the number of respondents."""
    yc, mc = np.asarray(yc).astype(int), np.asarray(mc).astype(int)
    cidx = np.repeat(np.arange(N_CELLS), mc)
    y = np.concatenate([np.r_[np.ones(a), np.zeros(m - a)] for a, m in zip(yc, mc)])
    return cidx, y


def network_draws_effective(states: np.ndarray, weights: np.ndarray, n_draws: int) -> float:
    """Effective number of network draws among weighted particles: 1 / sum of the squared
    weight shares of each draw (inverse Simpson index). Used before a move (Dynestyx
    weights) and after it (equal weights), so the two numbers are the same measure."""
    share = np.bincount(states[:, 0].astype(int), weights=weights, minlength=n_draws) / np.sum(weights)
    return float(1.0 / np.sum(share**2))


def resample_move_states(states, log_w, pi, h, k, src, base, yc_cum, mc_cum, rng, M=1000, steps=6):
    """validate_issp.resample_move applied to Dynestyx particles, given all accumulated
    counts (yc_cum, mc_cum). Returns the moved states (M, 14) and diagnostics. The
    number of distinct ancestors is read from a copy of the generator, which draws
    exactly the indices that resample_move draws first."""
    import copy

    lat = unpack(states, pi)
    wt = normalised(log_w)
    ancestors = copy.deepcopy(rng).choice(len(wt), M, p=wt)
    cidx, y = expand_counts(yc_cum, mc_cum)
    P, pis, acc, cur = resample_move(lat, wt, h, k, src, base, cidx, y, rng, None, M=M, steps=steps,
                                     return_latents=True)
    moved = pack(cur, pi)
    assert np.array_equal(pis, cur["pis"])
    # _calibrated stops its Newton steps for all particles together (|f| < 1e-8), so the
    # table recomputed from the moved latents agrees with P to that tolerance, not bit for bit
    table_diff = float(np.abs(_table(cur, h, k) - P).max())
    assert table_diff < 1e-6, table_diff
    diag = {"ess_before": ess(log_w), "accept": float(acc), "table_vs_P_max_abs_diff": table_diff,
            "distinct_ancestors": int(len(np.unique(ancestors))),
            "distinct_particles_after": int(len({r.tobytes() for r in moved})),
            "network_draws_effective_before": network_draws_effective(states, wt, len(pi)),
            "network_draws_effective_after": network_draws_effective(moved, np.full(len(moved), 1.0 / len(moved)),
                                                                     len(pi)),
            "network_draws_distinct_after": int(len(np.unique(moved[:, 0])))}
    return moved, diag


def inject(state, particles):
    """Filter state continuing from the given particles with equal (zero) log weights."""
    m = len(particles)
    return state._replace(particles=jnp.asarray(particles), log_weights=jnp.zeros(m),
                          ancestor_indices=jnp.arange(m))


def incremental_with_moves(model, pi, h, k, src, base, batches, n_particles, key, rng, threshold=500, M=1000,
                           timings=None):
    """Batches assimilated one at a time with compute_cuthbert_filter_update, keeping
    the filter state between them. After each batch, if the ESS is below `threshold`,
    the particles are resampled and moved by the original resample_move (given all
    counts so far) and the filter continues from the M moved particles.
    Returns, per batch: particles, log weights, and the move diagnostics or None.
    If `timings` is a list, the seconds of each phase are appended to it (building the
    filters, each Dynestyx update, each move); the results are the same."""
    import time

    def clock(phase, batch, tic):
        if timings is not None:
            timings.append({"phase": phase, "batch": batch, "seconds": time.perf_counter() - tic})
    from dynestyx.inference.integrations.cuthbert.discrete_filter import (
        build_cuthbert_filter,
        compute_cuthbert_filter_update,
    )
    tic = time.perf_counter()
    filt_n, _ = build_cuthbert_filter(model, dsx.configs.PFConfig(n_particles=n_particles, ess_threshold_ratio=0.0),
                                      key=key, want_parallel=False)
    filt_m, _ = build_cuthbert_filter(model, dsx.configs.PFConfig(n_particles=M, ess_threshold_ratio=0.0),
                                      key=key, want_parallel=False)
    clock("build_filters", None, tic)
    filt, state, out = filt_n, None, []
    yc_cum, mc_cum = np.zeros(N_CELLS), np.zeros(N_CELLS)
    for i, (yc, mc) in enumerate(batches):
        tic = time.perf_counter()
        state = compute_cuthbert_filter_update(model, filt, state, key, y=jnp.asarray(yc), u=jnp.asarray(mc),
                                               t=jnp.asarray(i + 1.0), t_prev=jnp.asarray(float(i)))
        yc_cum, mc_cum = yc_cum + yc, mc_cum + mc
        parts, log_w = np.asarray(state.particles), np.asarray(state.log_weights)
        clock("dynestyx_update", i, tic)
        diag = None
        if ess(log_w) < threshold:
            tic = time.perf_counter()
            moved, diag = resample_move_states(parts, log_w, pi, h, k, src, base, yc_cum, mc_cum, rng, M=M)
            state, filt = inject(state, moved), filt_m
            parts, log_w = moved, np.zeros(M)
            clock("move", i, tic)
        out.append((parts, log_w, diag))
    return out
