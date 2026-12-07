"""Array implementation of the breadth-first search of Algorithm 3 (one threshold omega).

This is the same search as ``methods._search_threshold_loop`` (the per-state Python loop, the reference
implementation, used for p > 62): the same states in the same frontier order, the same ``dedup`` merging rule (same
state -> keep, per local-score type, the prefix with the largest running minimum, the earliest on ties), the same
terminal paths and therefore the same scores S_i(omega), retained local scores L_i(omega) and number of states.  A
level of the search is held in numpy arrays (set bit masks, parent pointers and running minima; well under 100 bytes
per state) instead of one Python tuple per state (about 1 KB), and computed in a few vectorized passes:

* residual statistics: the conditioning sets a level needs are looked up and the missing ones computed together
  (``methods.BatchStatCache.stats_many``), one numpy call per set size.  Every set goes through the same LAPACK
  solve and BLAS products as ``ResidualStatCache.stats``, so the statistics are the same bit for bit;
* merging the search paths that reach the same state (``dedup``): one stable radix sort of the children (16-bit
  digits; ``_merge_fast``);
* the distinct conditioning sets of a level: direct addressing instead of sorting when 2^p is small.

``allowed`` restricts the variables that may be added to the candidate set (the greedy candidates of Section 5.3);
the screening itself always uses all variables.  ``cache`` must be a ``methods.BatchStatCache``.  Sets are int64 bit
masks, so p <= 62 (MAX_P); for p <= 29 the merge key (R, C, last candidate) is one packed int64, for 29 < p <= 62 its
three parts are sorted as separate keys.
"""
from __future__ import annotations

import numpy as np

CHILD_CHUNK = 4_000_000     # children generated per batch before merging (memory bound of the expansion)
PATH_CHUNK = 65_536         # terminal paths finalized per batch
MAX_P = 62                  # int64 bit masks
PACKED_MAX_P = 29           # largest p whose state key (R, C, k) fits into one int64

DIRECT_MAX_P = 22           # direct addressing over all 2^p sets (a 32 MB index array at p = 22)


def _popcount(a: np.ndarray, p: int) -> np.ndarray:
    cnt = np.zeros(a.shape, np.int64)
    for j in range(p):
        cnt += (a >> j) & 1
    return cnt


def _merge_lexsort(gen, Rc, Cc, kc, par_rel, m_rel, gen_rel, par_thr, m_thr, gen_thr, p, kb, packed):
    """Merge children with the same state (R set, C, last candidate k), with np.lexsort (the reference for
    ``_merge_fast``, and its fallback for inputs it does not expect).  The merged states come out in
    first-occurrence order (smallest generation index ``gen`` per state); for each local-score type the child with
    the largest running minimum ``m`` is kept, the earliest generation index on ties (the rule of the loop)."""
    R64 = Rc.astype(np.int64)
    C64 = Cc.astype(np.int64)
    k64 = kc.astype(np.int64)
    if packed:
        keys = ((R64 << (p + kb)) | (C64 << kb) | k64,)
    else:
        keys = (k64, C64, R64)                         # np.lexsort: the last key is the primary one
    o = np.lexsort((gen,) + keys)                      # state, then generation index
    newgrp = np.zeros(len(o), dtype=bool)
    if len(o):
        newgrp[0] = True
    for a in keys:
        s = a[o]
        newgrp[1:] |= s[1:] != s[:-1]
    starts = np.flatnonzero(newgrp)
    first = o[starts]                                  # first occurrence of every state (groups in key order)
    b_rel = np.lexsort((gen_rel, -m_rel) + keys)[starts]   # largest m first, earliest gen on ties
    b_thr = np.lexsort((gen_thr, -m_thr) + keys)[starts]
    new = np.argsort(gen[first], kind="stable")        # groups in first-occurrence order
    first, b_rel, b_thr = first[new], b_rel[new], b_thr[new]
    return (gen[first], Rc[first], Cc[first], kc[first],
            par_rel[b_rel], m_rel[b_rel], gen_rel[b_rel], par_thr[b_thr], m_thr[b_thr], gen_thr[b_thr])


def _update(S, L, R, G):
    """Vectorized ``methods.update_path_scores`` for the terminal paths in the rows of R (candidates) and G (local
    scores): path score g = min_t [G_t]_+; S_i = max(S_i, g over the paths containing i); L_i = the largest [G_t]_+
    among the paths attaining S_i (kept and combined with the current L_i when S_i does not change).  In place."""
    Gt = np.maximum(G, 0.0)
    g = Gt.min(axis=1)
    gb = np.broadcast_to(g[:, None], R.shape)
    cS = np.zeros_like(S)
    np.maximum.at(cS, R.ravel(), gb.ravel())
    att = gb == cS[R]
    cL = np.full_like(L, -np.inf)
    np.maximum.at(cL, R[att], Gt[att])
    gt = cS > S
    eq = cS == S
    L[:] = np.where(gt, cL, np.where(eq, np.maximum(L, cL), L))
    S[:] = np.maximum(S, cS)


def _finalize(term, level, k_arr, g_rel, g_thr, par_rel, par_thr, levels, out, trace, omega):
    """Terminal states ``term`` (frontier order) of ``level``: reconstruct both prefixes through the parent
    pointers and update the threshold-specific scores and retained local scores ``out`` = (S_rel, L_rel, S_thr,
    L_thr)."""
    S_rel, L_rel, S_thr, L_thr = out
    t = level
    for c0 in range(0, len(term), PATH_CHUNK):
        idx = term[c0:c0 + PATH_CHUNK]
        n = len(idx)
        Rr = np.empty((n, t), np.int64)
        Rt = np.empty((n, t), np.int64)
        Gr = np.empty((n, t))
        Gt = np.empty((n, t))
        Rr[:, t - 1] = k_arr[idx]
        Rt[:, t - 1] = k_arr[idx]
        Gr[:, t - 1] = g_rel[idx]
        Gt[:, t - 1] = g_thr[idx]
        cr = par_rel[idx]
        ct = par_thr[idx]
        for lvl in range(t - 1, 0, -1):
            lk, lg_rel, lg_thr, lpr, lpt = levels[lvl - 1]
            Rr[:, lvl - 1] = lk[cr]
            Gr[:, lvl - 1] = lg_rel[cr]
            cr = lpr[cr]
            Rt[:, lvl - 1] = lk[ct]
            Gt[:, lvl - 1] = lg_thr[ct]
            ct = lpt[ct]
        if trace is not None:
            for i in range(n):
                trace.append({"omega": omega, "R": tuple(int(v) for v in Rr[i]), "G_rel": tuple(float(v) for v in Gr[i]),
                              "R_thr": tuple(int(v) for v in Rt[i]), "G_thr": tuple(float(v) for v in Gt[i])})
        _update(S_rel, L_rel, Rr, Gr)
        _update(S_thr, L_thr, Rt, Gt)


def _unique_inverse(a: np.ndarray, p: int):
    """np.unique(a, return_inverse=True) for int64 bit masks of p variables (same output)."""
    if p <= DIRECT_MAX_P and len(a) >= ((1 << p) >> 6):
        seen = np.zeros(1 << p, dtype=bool)
        seen[a] = True
        u = np.flatnonzero(seen)                       # sorted, as np.unique
        idx = np.empty(1 << p, dtype=np.intp)
        idx[u] = np.arange(len(u))
        return u.astype(np.int64, copy=False), idx[a]
    return np.unique(a, return_inverse=True)


def _radix_argsort(parts) -> np.ndarray:
    """Stable argsort by several non-negative int64 keys, ``parts`` = [(array, number of bits), ...] from the least
    to the most significant key: LSD radix sort on 16-bit digits (numpy sorts 16-bit integers stably by radix sort).
    The same permutation as np.lexsort([a for a, _ in parts])."""
    digits = [((a >> shift) & 0xFFFF).astype(np.uint16) for a, nbits in parts
              for shift in range(0, max(int(nbits), 1), 16)]
    o = np.argsort(digits[0], kind="stable")
    for d in digits[1:]:
        o = o[np.argsort(d[o], kind="stable")]
    return o


def _merge_fast(gen, Rc, Cc, kc, par_rel, m_rel, gen_rel, par_thr, m_thr, gen_thr, p, kb, packed):
    """``_merge_lexsort`` (same arguments, same output) with one stable radix sort.

    The children arrive in increasing generation index ``gen`` (within a batch of children, and when the merged
    states of the earlier batches are followed by those of a new batch), so a stable sort by state alone orders
    every state's children by ``gen``.  Per state and local-score type the child with the largest running minimum
    ``m`` is kept, the smallest ``gen_rel`` / ``gen_thr`` on ties, and the states come out in first-occurrence
    order.  Inputs outside these assumptions (not increasing ``gen``, NaN in ``m``) go to ``_merge_lexsort``."""
    n = len(gen)
    if n < 2 or not bool(np.all(gen[1:] > gen[:-1])) or np.isnan(m_rel).any() or np.isnan(m_thr).any():
        return _merge_lexsort(gen, Rc, Cc, kc, par_rel, m_rel, gen_rel, par_thr, m_thr, gen_thr, p=p, kb=kb,
                              packed=packed)
    R64 = Rc.astype(np.int64)
    C64 = Cc.astype(np.int64)
    k64 = kc.astype(np.int64)
    newgrp = np.empty(n, dtype=bool)
    newgrp[0] = True
    if packed:
        key = (R64 << (p + kb)) | (C64 << kb) | k64
        o = _radix_argsort([(key, 2 * p + kb)])        # = np.lexsort((gen, key)), since gen increases
        sk = key[o]
        np.not_equal(sk[1:], sk[:-1], out=newgrp[1:])
        del key, sk
    else:
        keys = (k64, C64, R64)                         # np.lexsort: the last key is the primary one
        o = _radix_argsort([(k64, kb), (C64, p), (R64, p)])     # = np.lexsort((gen,) + keys)
        newgrp[1:] = False
        for a in keys:
            s = a[o]
            newgrp[1:] |= s[1:] != s[:-1]
    del R64, C64, k64
    starts = np.flatnonzero(newgrp)
    grp = np.cumsum(newgrp) - 1                        # state (group) of every sorted position
    ng = len(starts)
    first = o[starts]                                  # first occurrence (smallest gen) of every state

    def best(m, g):
        ms = m[o]
        cand = ms == np.maximum.reduceat(ms, starts)[grp]          # largest running minimum of the state
        gs = np.where(cand, g[o], np.iinfo(g.dtype).max)
        pick = np.flatnonzero(cand & (gs == np.minimum.reduceat(gs, starts)[grp]))   # earliest among those
        return o[pick] if len(pick) == ng else None

    b_rel = best(m_rel, gen_rel)
    b_thr = best(m_thr, gen_thr)
    if b_rel is None or b_thr is None:                 # repeated generation indices: not expected; use the reference
        return _merge_lexsort(gen, Rc, Cc, kc, par_rel, m_rel, gen_rel, par_thr, m_thr, gen_thr, p=p, kb=kb,
                              packed=packed)
    # states in first-occurrence order = increasing input position of their first child (input in gen order)
    mark = np.zeros(n, dtype=bool)
    mark[first] = True
    state_at = np.empty(n, dtype=np.intp)
    state_at[first] = np.arange(ng)
    order = state_at[np.flatnonzero(mark)]
    first, b_rel, b_thr = first[order], b_rel[order], b_thr[order]
    return (gen[first], Rc[first], Cc[first], kc[first],
            par_rel[b_rel], m_rel[b_rel], gen_rel[b_rel], par_thr[b_thr], m_thr[b_thr], gen_thr[b_thr])


def search_threshold(cache, omega: float, max_depth=None, dedup: bool = False, allowed=None, trace=None,
                     packed=None):
    """One pass of Algorithm 3 for threshold ``omega`` on the residual statistics of ``cache`` (a
    ``methods.BatchStatCache``).  Returns (S_rel, L_rel, S_thr, L_thr, n_states), equal to the output of
    ``methods._search_threshold_loop``.

    ``allowed``: bit mask of the variables that may be added to the candidate set (None = all).
    ``packed``: force (True) or avoid (False) the single packed merge key; default: packed iff p <= 29.  Both give
    the same result (the option exists for testing)."""
    p = cache.p
    if p > MAX_P:
        raise ValueError(f"search_fast supports p <= {MAX_P} (int64 bit masks)")
    if packed is None:
        packed = p <= PACKED_MAX_P
    elif packed and p > PACKED_MAX_P:
        raise ValueError(f"the packed key needs p <= {PACKED_MAX_P}")
    Z = cache.z
    out = (np.zeros(p), np.zeros(p), np.zeros(p), np.zeros(p))
    A0 = [i for i in range(p) if Z[i] > omega]
    N0 = 0
    for i in range(p):
        if not Z[i] > omega:
            N0 |= 1 << i
    if len(A0) == 0:
        return (*out, 0)
    allow = None if allowed is None else int(allowed)
    if len(A0) == 1:
        r = A0[0]
        if allow is None or (allow >> r) & 1:
            M_r = cache.stats(N0)[r]
            g = (M_r - omega) / omega
            _update(out[0], out[1], np.array([[r]]), np.array([[g]]))
            _update(out[2], out[3], np.array([[r]]), np.array([[g]]))
        return (*out, 0)
    start_vars = [k for k in A0 if allow is None or (allow >> k) & 1]
    if not start_vars:
        return (*out, 0)

    kb = int(p).bit_length()
    mdt = np.int32 if p <= 31 else np.int64           # storage type of the set masks
    bits = np.int64(1) << np.arange(p, dtype=np.int64)
    allow64 = np.int64(-1) if allow is None else np.int64(allow)
    k_arr = np.array(start_vars, dtype=np.int8)
    R_arr = (np.int64(1) << k_arr.astype(np.int64)).astype(mdt)
    C_arr = (np.int64(N0) | R_arr.astype(np.int64)).astype(mdt)
    par_rel = np.full(len(k_arr), -1, np.int32)
    par_thr = par_rel.copy()
    mprev_rel = np.full(len(k_arr), np.inf)
    mprev_thr = mprev_rel.copy()
    levels = []
    n_states = 0
    depth_limit = len(A0) if max_depth is None else min(len(A0), max_depth)

    for level in range(1, depth_limit + 1):
        ns = len(k_arr)
        n_states += ns
        k64 = k_arr.astype(np.int64)
        C64 = C_arr.astype(np.int64)
        # residual statistics given C (for the aberrancy of the unexplained variables D = complement of C)
        # and given C \ {k} (candidate statistic of the last chosen variable k), one regression per distinct set
        uC, invC = _unique_inverse(C64, p)
        Mmat = cache.stats_many(uC)
        uK, invK = _unique_inverse(C64 & ~(np.int64(1) << k64), p)
        M_r = cache.stats_many(uK)[invK, k64]
        inD = ~np.isnan(Mmat)                          # NaN marks the variables of C
        with np.errstate(invalid="ignore"):
            ab = (Mmat > omega) & inD
        nonab = inD & ~ab
        Acur_mask = (ab * bits).sum(axis=1)
        nonab_mask = (nonab * bits).sum(axis=1)
        a_min = np.where(ab, Mmat, np.inf).min(axis=1)
        has_N = nonab.any(axis=1)
        U = np.where(nonab, Mmat, -np.inf).max(axis=1)
        # local scores of every state (methods._local_scores, vectorized)
        L = np.minimum(a_min[invC], M_r)
        hN = has_N[invC]
        Us = U[invC]
        denom = np.maximum(Us, 1.0)
        g_bd = (L - omega) / omega                     # boundary convention: no normal variables
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            g_rel = np.where(hN, (L - Us) / denom, g_bd)
            g_thr = np.where(hN, np.minimum(L / omega - 1.0, omega / denom - 1.0), g_bd)
        terminal = Acur_mask[invC] == 0                # nothing aberrant left (includes D empty)
        if terminal.any():
            _finalize(np.flatnonzero(terminal), level, k_arr, g_rel, g_thr, par_rel, par_thr, levels, out,
                      trace, omega)
            break
        if level == depth_limit:
            break
        levels.append((k_arr, g_rel, g_thr, par_rel, par_thr))
        m_rel = np.minimum(mprev_rel, g_rel)
        m_thr = np.minimum(mprev_thr, g_thr)
        # children: for every state one child per aberrant unexplained variable that may be added, in increasing
        # index order (all aberrant variables stay in the response set D of the child)
        Achild = Acur_mask & allow64
        cntC = _popcount(Achild, p)
        maxc = int(cntC.max())
        if maxc == 0:                                  # every state is a dead end
            break
        bitmat = ((Achild[:, None] >> np.arange(p, dtype=np.int64)) & 1).astype(bool)
        order_bits = np.argsort(~bitmat, axis=1, kind="stable")[:, :maxc].astype(np.int8)
        cnt = cntC[invC]
        offs = np.cumsum(cnt) - cnt                    # generation index of each state's first child
        total = int(offs[-1] + cnt[-1])
        if total == 0:
            break
        gdt = np.int32 if total < 2**31 - 1 else np.int64
        nonab_state = nonab_mask[invC]
        running = None                                 # merged children of the batches processed so far
        start = 0
        while start < ns:
            end = int(np.searchsorted(offs, offs[start] + CHILD_CHUNK, side="right"))
            end = min(max(end, start + 1), ns)
            cnt_s = cnt[start:end]
            tot_s = int(cnt_s.sum())
            if tot_s == 0:
                start = end
                continue
            parent = np.repeat(np.arange(start, end, dtype=np.int64), cnt_s)
            gen = np.arange(offs[start], offs[start] + tot_s, dtype=gdt)
            kc = order_bits[invC[parent], gen.astype(np.int64) - offs[parent]]
            kc64 = kc.astype(np.int64)
            Rc = (R_arr[parent].astype(np.int64) | (np.int64(1) << kc64)).astype(mdt)
            Cc = (C64[parent] | nonab_state[parent] | (np.int64(1) << kc64)).astype(mdt)
            par32 = parent.astype(np.int32)
            chunk = (gen, Rc, Cc, kc, par32, m_rel[parent], gen, par32, m_thr[parent], gen)
            del kc64, parent
            if dedup:
                chunk = _merge_fast(*chunk, p=p, kb=kb, packed=packed)
                if running is not None:                # same rule across batches (max m, earliest gen on ties)
                    chunk = _merge_fast(*[np.concatenate([a, b]) for a, b in zip(running, chunk)], p=p, kb=kb,
                                        packed=packed)
                running = chunk
            else:
                running = chunk if running is None else tuple(np.concatenate([a, b]) for a, b in zip(running, chunk))
            start = end
        _, R_arr, C_arr, k_arr, par_rel, mprev_rel, _, par_thr, mprev_thr, _ = running
    return (*out, n_states)
