"""V3-derived masked Gaussian CA-HMM; labels only in fit, never in filter. """
import numpy as np
from scipy.optimize import minimize
from sklearn.cluster import KMeans
try:
    import numba
    HAVE_NUMBA=True
except ImportError:
    HAVE_NUMBA=False
EPS_LABEL=.02
EMIS_CTX_RIDGE=10.
SHARED_CONTEXT_SHIFT=True
EM_MAX_ITER=20
EM_TOL=1e-4
N_RESTARTS=1
OBS_COLS=["loss_logit","rtt_log","jitter_log","rssi_dbm","sinr_db","ap_frames_log","retry_logit","phy_rate_mbps","downshifts_log","busy_logit"]
def _fb_scaled(A, B, pi):
    """Scaled forward-backward. A: (T,K,K) with A[t] used for t-1 -> t; B: (T,K) emission
    likelihoods divided by a per-row constant (floored, never all zero). Returns alpha_hat,
    beta (normalised per step) and log c; log-likelihood = sum(log c) + sum of row constants."""
    T, K = B.shape
    alpha = np.empty((T, K)); beta = np.empty((T, K)); logc = np.empty(T)
    a = pi * B[0]; c = a.sum(); c = c if c > 0 else 1e-300
    alpha[0] = a / c; logc[0] = np.log(c)
    for t in range(1, T):
        a = np.zeros(K)
        for i in range(K):
            ai = alpha[t - 1, i]
            for j in range(K):
                a[j] += ai * A[t, i, j]
        a *= B[t]
        c = a.sum(); c = c if c > 0 else 1e-300
        alpha[t] = a / c; logc[t] = np.log(c)
    beta[T - 1] = 1.0
    for t in range(T - 2, -1, -1):
        tmp = B[t + 1] * beta[t + 1]
        tot = 0.0
        for i in range(K):
            s = 0.0
            for j in range(K):
                s += A[t + 1, i, j] * tmp[j]
            beta[t, i] = s
            tot += s
        # beta is defined up to a per-step constant; normalising it by its own sum
        # (not by the forward scale) cannot overflow
        if tot > 0:
            beta[t] /= tot
        else:
            beta[t] = 1.0
    return alpha, beta, logc

def _filter_scaled(A, B, pi):
    T, K = B.shape
    out = np.empty((T, K))
    a = pi * B[0]; c = a.sum(); out[0] = a / (c if c > 0 else 1e-300)
    for t in range(1, T):
        a = np.zeros(K)
        for i in range(K):
            ai = out[t - 1, i]
            for j in range(K):
                a[j] += ai * A[t, i, j]
        a *= B[t]
        c = a.sum(); out[t] = a / (c if c > 0 else 1e-300)
    return out

if HAVE_NUMBA:
    _fb_scaled = numba.njit(_fb_scaled)
    _filter_scaled = numba.njit(_filter_scaled)


class CAHMM:
    def __init__(self, K=4, ctx_trans=True, ctx_emis=True, use_labels=True,
                 eps_label=EPS_LABEL, lam=1.0, seed=0, name="CA-HMM"):
        self.K, self.ctx_trans, self.ctx_emis = K, ctx_trans, ctx_emis
        self.use_labels, self.eps, self.lam, self.seed, self.name = use_labels, eps_label, lam, seed, name
        K1 = K - 1
        adm = np.zeros((K, K), bool)
        for i in range(K):
            adm[i, i] = True
            adm[i, 0] = True                  # recover to Healthy
            adm[i, K1] = True                 # fall to Outage
            if i > 0: adm[i, i - 1] = True    # adjacent better
            if i < K1: adm[i, i + 1] = True   # adjacent worse
        self.adm = adm

    # --- design matrices -------------------------------------------------
    def _pt(self, C):
        return np.c_[np.ones(len(C)), C] if self.ctx_trans else np.ones((len(C), 1))

    def _pe(self, C):
        return np.c_[np.ones(len(C)), C] if self.ctx_emis else np.ones((len(C), 1))

    # --- model pieces ----------------------------------------------------
    def transitions(self, C):
        P = self._pt(C)
        logits = np.einsum("tp,ijp->tij", P, self.theta)
        logits[:, ~self.adm] = -np.inf
        logits -= logits.max(axis=2, keepdims=True)
        A = np.exp(logits)
        return A / A.sum(axis=2, keepdims=True)

    def log_emission(self, O, C, y=None):
        P = self._pe(C)
        mean = np.einsum("tp,kdp->tkd", P, self.W)
        obs = ~np.isnan(O)
        Oz = np.where(obs, O, 0.0)
        z = (Oz[:, None, :] - mean) ** 2 / self.var[None] + np.log(2 * np.pi * self.var)[None]
        le = -0.5 * np.sum(np.where(obs[:, None, :], z, 0.0), axis=2)
        if y is not None and self.use_labels:
            lab = np.where(y[:, None] == 1, np.log(self.eps), np.log1p(-self.eps)) * np.ones((1, self.K))
            lab[:, -1] = np.where(y == 1, np.log1p(-self.eps), np.log(self.eps))
            le = le + lab
        return le

    def _estep(self, O, C, y):
        A = self.transitions(C)
        le = self.log_emission(O, C, y)
        m = le.max(1, keepdims=True)
        B = np.exp(np.maximum(le - m, -700.0))   # floor: a forward step can never become exactly zero
        alpha, beta, logc = _fb_scaled(A, B, self.pi)
        ll = logc.sum() + m.sum()
        gamma = alpha * beta
        gamma /= np.maximum(gamma.sum(1, keepdims=True), 1e-300)
        # xi[t] for t-1 -> t, t>=1, normalised per step
        xi = alpha[:-1, :, None] * A[1:] * (B[1:] * beta[1:])[:, None, :]
        xi /= np.maximum(xi.sum(axis=(1, 2), keepdims=True), 1e-300)
        return ll, gamma, xi

    # --- initialisation --------------------------------------------------
    def _init(self, seqs, seed):
        K, d = self.K, seqs[0][0].shape[1]
        O = np.vstack([s[0] for s in seqs]); C = np.vstack([s[1] for s in seqs]); y = np.concatenate([s[2] for s in seqs])
        rng = np.random.default_rng(seed)
        Ofill = np.nan_to_num(O, nan=0.0)
        snr_col, loss_col = OBS_COLS.index("sinr_db"), OBS_COLS.index("loss_logit")
        if self.use_labels:
            pool = np.flatnonzero(y == 0)
            pick = rng.choice(pool, min(30_000, len(pool)), replace=False)
            km = KMeans(K - 1, n_init=3, random_state=int(seed)).fit(Ofill[pick])
            order = np.argsort(-km.cluster_centers_[:, snr_col])   # Healthy = highest SINR
            lab = np.full(len(O), K - 1)
            lab[pool] = np.argsort(order)[km.predict(Ofill[pool])]
        else:
            pick = rng.choice(len(O), min(30_000, len(O)), replace=False)
            km = KMeans(K, n_init=3, random_state=int(seed)).fit(Ofill[pick])
            order = np.argsort(km.cluster_centers_[:, loss_col])   # severity by loss
            lab = np.argsort(order)[km.predict(Ofill)]
        pe = self._pe(C[:1]).shape[1]
        self.W = np.zeros((K, d, pe)); self.var = np.ones((K, d))
        for k in range(K):
            Ok = O[lab == k]
            if len(Ok) < 10:
                Ok = O
            mu = np.nanmean(Ok, 0); v = np.nanvar(Ok, 0)
            self.W[k, :, 0] = np.nan_to_num(mu, nan=0.0)
            self.var[k] = np.clip(np.nan_to_num(v, nan=1.0), 0.05, None)
        pt = self._pt(C[:1]).shape[1]
        self.theta = np.zeros((K, K, pt))
        for i in range(K):
            for j in range(K):
                if self.adm[i, j] and i != j:
                    self.theta[i, j, 0] = np.log(0.01)        # beta = 0: homogeneous start
        self.pi = np.full(K, 0.99 / (K - 1)); self.pi[-1] = 0.01

    # --- M-steps ---------------------------------------------------------
    def _mstep_emissions(self, XtWX, XtWy, Wyy, Wsum):
        K, d, pe = self.W.shape
        pen = np.full(pe, EMIS_CTX_RIDGE); pen[0] = 1e-6          # do not shrink state means
        for j in range(d):
            if SHARED_CONTEXT_SHIFT and pe > 1:
                # unknowns: [mu_1..mu_K, w] with mean mu_k + w'c shared across states
                n = K + pe - 1
                M = np.zeros((n, n)); rhs = np.zeros(n)
                for k in range(K):
                    M[k, k] += XtWX[k, j, 0, 0] + 1e-6
                    M[k, K:] += XtWX[k, j, 0, 1:]; M[K:, k] += XtWX[k, j, 1:, 0]
                    M[K:, K:] += XtWX[k, j, 1:, 1:]
                    rhs[k] = XtWy[k, j, 0]; rhs[K:] += XtWy[k, j, 1:]
                M[K:, K:] += np.diag(pen[1:])
                sol = np.linalg.solve(M, rhs)
                betas = [np.r_[sol[k], sol[K:]] for k in range(K)]
            else:
                betas = [np.linalg.solve(XtWX[k, j] + np.diag(pen), XtWy[k, j]) if Wsum[k, j] > 1e-6
                         else self.W[k, j] for k in range(K)]
            for k in range(K):
                if Wsum[k, j] < 1e-6:
                    continue
                b = betas[k]
                rss = Wyy[k, j] - 2 * b @ XtWy[k, j] + b @ XtWX[k, j] @ b
                self.W[k, j] = b
                self.var[k, j] = max(rss / Wsum[k, j], 0.02)

    def _mstep_transitions(self, S, Pu):
        K = self.K
        for i in range(K):
            js = [j for j in range(K) if self.adm[i, j] and j != i]
            cols = [i] + js
            T = S[:, i, cols]                     # (U, |A_i|) soft counts, self first
            if T.sum() <= 0:
                continue
            pdim = Pu.shape[1]
            x0 = self.theta[i, js, :].reshape(-1)
            def obj(flat):
                Bm = np.vstack([np.zeros(pdim), flat.reshape(len(js), pdim)])
                eta = Pu @ Bm.T
                eta -= eta.max(1, keepdims=True)
                logp = eta - np.log(np.exp(eta).sum(1, keepdims=True))
                f = -(T * logp).sum()
                p = np.exp(logp)
                grad = ((p * T.sum(1, keepdims=True) - T).T @ Pu)[1:]
                reg = flat.reshape(len(js), pdim).copy(); reg[:, 0] = 0.0
                f += 0.5 * self.lam * (reg ** 2).sum()
                grad = grad + self.lam * reg
                return f, grad.reshape(-1)
            res = minimize(obj, x0, jac=True, method="L-BFGS-B", options={"maxiter": 50})
            if np.all(np.isfinite(res.x)):
                self.theta[i, js, :] = res.x.reshape(len(js), pdim)

    def fit(self, seqs, ctx_ids, Cu, max_iter=EM_MAX_ITER, tol=EM_TOL, n_restarts=N_RESTARTS, verbose=True):
        """seqs: list of (O, C, y) per link; ctx_ids: per-seq int ids into Cu (unique contexts)."""
        best = None
        for r in range(n_restarts):
            self._init(seqs, self.seed + r)
            ll_hist = self._run_em(seqs, ctx_ids, Cu, max_iter, tol)
            if verbose:
                print(f"  {self.name} restart {r+1}: {len(ll_hist)} iters, LL={ll_hist[-1]:.1f}")
            ll_r = sum(self._estep(O, C, y)[0] for O, C, y in seqs) if np.isfinite(ll_hist[-1]) else -np.inf   # a diverged restart never wins
            if best is None or ll_r > best[0]:
                ll_hist.append(ll_r)
                best = (ll_hist[-1], self.theta.copy(), self.W.copy(), self.var.copy(), self.pi.copy(), ll_hist)
        if best is None or not np.isfinite(best[0]): raise RuntimeError("HMM fit diverged")
        self.loglik, self.theta, self.W, self.var, self.pi, self.ll_history = best
        self.n_obs = sum(len(s[0]) for s in seqs)
        return self

    def _run_em(self, seqs, ctx_ids, Cu, max_iter, tol):
        K, d = self.K, seqs[0][0].shape[1]
        Pu = self._pt(Cu)
        hist = []
        for it in range(max_iter):
            S = np.zeros((len(Cu), K, K))
            pe = self.W.shape[2]
            XtWX = np.zeros((K, d, pe, pe)); XtWy = np.zeros((K, d, pe))
            Wyy = np.zeros((K, d)); Wsum = np.zeros((K, d)); pi_acc = np.zeros(K)
            total = 0.0
            for (O, C, y), ids in zip(seqs, ctx_ids):
                ll, gamma, xi = self._estep(O, C, y)
                total += ll
                pi_acc += gamma[0]
                np.add.at(S, ids[1:], xi)
                X = self._pe(C); obs = ~np.isnan(O); Oz = np.where(obs, O, 0.0)
                w = gamma[:, :, None] * obs[:, None, :]          # (T,K,d)
                XtWX += np.einsum("tkd,tp,tq->kdpq", w, X, X, optimize=True)
                XtWy += np.einsum("tkd,tp,td->kdp", w, X, Oz, optimize=True)
                Wyy += np.einsum("tkd,td->kd", w, Oz ** 2)
                Wsum += w.sum(0)
            hist.append(total)
            if not np.isfinite(total):
                break                              # diverged restart: stop now, fit() discards it
            # emissions
            self._mstep_emissions(XtWX, XtWy, Wyy, Wsum)
            self.pi = np.clip(pi_acc / pi_acc.sum(), 1e-4, None); self.pi /= self.pi.sum()
            self._mstep_transitions(S, Pu)
            if it > 0 and abs(hist[-1] - hist[-2]) / (abs(hist[-2]) + 1e-12) < tol:
                break
        return hist

    def n_params(self):
        pt = self.theta.shape[2]
        n_trans = (self.adm.sum() - self.K) * pt
        K, d, pe = self.W.shape
        n_emis = (K * d + d * (pe - 1)) if (SHARED_CONTEXT_SHIFT and pe > 1) else self.W.size
        return int(n_trans + n_emis + self.var.size + self.K - 1)

    def bic(self):
        return -2 * self.loglik + self.n_params() * np.log(self.n_obs)

    # --- online use ------------------------------------------------------
    def filter(self, O, C):
        A = self.transitions(C)
        le = self.log_emission(O, C)
        B = np.exp(np.maximum(le - le.max(1, keepdims=True), -700.0))
        return _filter_scaled(A, B, self.pi)

