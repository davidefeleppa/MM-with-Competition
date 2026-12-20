from random import random
import numpy as np
from scipy import integrate
from tqdm import tqdm
from scipy.integrate import solve_ivp


class environment:
    """
    Model parameters for the environment.
    """
    def __init__(self, alpha0, kappa_alpha, sigma_alpha, S0, sigma_s, T, Nt):
        self.alpha0 = alpha0
        self.kappa_alpha = kappa_alpha
        self.sigma_alpha = sigma_alpha
        self.T = T
        self.S0 = S0
        self.sigma_s = sigma_s
        self.Nt = Nt
        self.dt = self.T/self.Nt
        self.timesteps = np.linspace(0, self.T, num = (Nt+1))

    def simulate_BM_with_drift(self, x0=0, mu=0, sigma=1, nsims=1):
        x = np.zeros((nsims, self.Nt+1))
        x[:,0] = x0
        dt = self.T/(self.Nt)
        errs = np.random.randn(nsims, self.Nt)
        for t in range(self.Nt):
            x[:, t + 1] = x[:, t] + dt * mu + np.sqrt(dt) * sigma * errs[:, t]
        return x

    def simulate_alpha(self, nsims = 1):
        dt = self.T/(self.Nt)
        alpha = np.zeros((nsims, self.Nt+1))
        alpha[:, 0] = self.alpha0
        for it in range(self.Nt):
            alpha[:, it+1] = alpha[:, it] - self.kappa_alpha*alpha[:, it]*dt + self.sigma_alpha*np.random.randn( nsims, 1)*np.sqrt(dt)
        return alpha

    def simulate_stock(self, alpha):
        nsims, nsteps = alpha.shape
        dt = self.T/(nsteps-1)
        S = np.zeros_like(alpha)
        S[:, 0] = self.S0
        for it in range(nsteps-1):
            S[:, it+1] = S[:, it] + alpha[:, it]*dt + self.sigma_s* np.random.randn(nsims,)*np.sqrt(dt) 
        return S     
    




class exchange_multiple_MMs:
    def __init__(self, env, list_of_MMs, kappa, Lambda, list_of_TFs=None, nsims = 1):
        self.env = env
        self.list_of_MMs = list_of_MMs
        if list_of_TFs is not None:
            self.list_of_TFs = list_of_TFs
            self.n_TFs = len(list_of_TFs)
        self.kappa = kappa
        self.Lambda = Lambda
        self.nsims = nsims
        self.n_MMs = len(list_of_MMs)
        self.a0vector = np.zeros((self.n_MMs,1))
        self.aQvector = np.zeros((self.n_MMs,1))
        self.aQMvector = np.zeros((self.n_MMs,1))
        for i, MM in enumerate(list_of_MMs):
            self.a0vector[i] = MM.a0
            self.aQvector[i] = MM.aQ
            self.aQMvector[i] = MM.aQM
        
    def trade_or_not(self, delta_b, delta_a, max_exponent=50.0):
        """
        Numerically-stable trade arrival.

        Uses intensity:
            lam_a = Lambda * exp(-kappa * delta_a)
            lam_b = Lambda * exp(-kappa * delta_b)

        and converts to per-step arrival probability via Poisson:
            p = 1 - exp(-lam * dt)

        Accepts delta_* as (nsims,) or (nsims,1).
        Returns boolean arrays of shape (nsims,).
        """
        delta_b = np.asarray(delta_b).reshape(-1)
        delta_a = np.asarray(delta_a).reshape(-1)

        # Exponent arguments
        xb = -self.kappa * delta_b
        xa = -self.kappa * delta_a

        # Prevent exp overflow: exp(50) ~ 3e21, already "huge enough"
        xb = np.clip(xb, -max_exponent, max_exponent)
        xa = np.clip(xa, -max_exponent, max_exponent)

        # Intensities (rates)
        lam_b = self.Lambda * np.exp(xb)
        lam_a = self.Lambda * np.exp(xa)

        # Convert rate to probability of >=1 arrival in dt (Poisson)
        # Stable for small lam*dt, and saturates to 1 for large lam*dt.
        p_b = 1.0 - np.exp(-lam_b * self.env.dt)
        p_a = 1.0 - np.exp(-lam_a * self.env.dt)

        u_b = np.random.rand(delta_b.size)
        u_a = np.random.rand(delta_a.size)

        indicators_b = (u_b <= p_b)
        indicators_a = (u_a <= p_a)

        return indicators_b, indicators_a
        


    @staticmethod
    def random_argmin(x, axis=0, rng=None, atol=0.0, rtol=0.0):
        x = np.asarray(x)
        rng = np.random.default_rng() if rng is None else rng

        min_vals = np.min(x, axis=axis, keepdims=True)

        if atol == 0.0 and rtol == 0.0:
            mask = (x == min_vals)
        else:
            mask = np.isclose(x, min_vals, atol=atol, rtol=rtol)

        scores = rng.random(x.shape)
        scores = np.where(mask, scores, -1.0)

        return np.argmax(scores, axis=axis)


    def run_episode(self):
        inventories = np.zeros((self.n_MMs, self.nsims, self.env.Nt + 1), dtype=float)
        inventories_by_others = np.zeros((self.n_MMs, self.nsims, self.env.Nt), dtype=float)

        delta_a_min_mkt = np.zeros((self.nsims, self.env.Nt), dtype=float)
        delta_b_min_mkt = np.zeros((self.nsims, self.env.Nt), dtype=float)
        
        St = self.env.simulate_stock(np.zeros((self.nsims, self.env.Nt+1)))
        midprice = np.zeros((self.nsims, self.env.Nt))
        delta_a_min = np.zeros((self.nsims,))
        delta_b_min = np.zeros((self.nsims,))
        a0  = np.repeat(self.a0vector,  self.nsims, axis=1)
        aQ  = np.repeat(self.aQvector,  self.nsims, axis=1)
        aQM = np.repeat(self.aQMvector, self.nsims, axis=1)

        sim_idx = np.arange(self.nsims)

        for it in range(self.env.Nt):
            inv_t = inventories[:, :, it]  # (n_MMs, nsims)
            
            sum_inv = np.sum(inv_t, axis=0)  # (nsims,)
            others = sum_inv[None, :] - inv_t  # (n_MMs, nsims)
            inventories_by_others[:,:,it] = others

            delta_a = a0 - aQ * inv_t - aQM * others
            delta_b = a0 + aQ * inv_t + aQM * others
            
            delta_a_min_mkt[:,it] = np.min(delta_a, axis = 0)
            delta_b_min_mkt[:,it] = np.min(delta_b, axis = 0)

            midprice[:,it] = St[:,it] + (delta_a_min_mkt[:,it] + delta_b_min_mkt[:,it])/2

            idx_a = self.random_argmin(x=delta_a, axis=0)  # (nsims,)
            idx_b = self.random_argmin(x=delta_b, axis=0)  # (nsims,)
            delta_a_min = delta_a[idx_a, sim_idx]     # (nsims,)
            delta_b_min = delta_b[idx_b, sim_idx]     # (nsims,)

            indicators_b, indicators_a = self.trade_or_not(delta_b_min, delta_a_min)

            ind_a = indicators_a.astype(float).ravel()  # (nsims,)
            ind_b = indicators_b.astype(float).ravel()  # (nsims,)

            # carry forward ALL inventories first
            inventories[:, :, it + 1] = inv_t

            # then apply per-simulation winning MM updates
            inventories[idx_a, sim_idx, it + 1] -= ind_a
            inventories[idx_b, sim_idx, it + 1] += ind_b

            #if self.list_of_TFs is not None:
            #    for itf, tf in enumerate(self.list_of_MMs):
            #        XXXXXX=1
            #        #signal = tf.compute_signal(midprice[])

        return  inventories, inventories_by_others, delta_a_min_mkt, delta_b_min_mkt

            
    
class market_maker:
    def __init__(self, a0, aQ, aQM):
        """
        delta_pm = a0 mp aQ * Q pm aQM * QM
        """
        self.a0 = a0
        self.aQ = aQ
        self.aQM = aQM
        
    def get_quotes(self, Q, QM = 0):
        return self.a0 + self.aQ * Q - self.aQM * QM, self.a0 - self.aQ * Q + self.aQM * QM

    
    
class trend_follower_MA:
    def __init__(self, D1, D2):
        """
        D1: decay / lookback for the fast EWMA
        D2: decay / lookback for the slow EWMA
        """
        assert D1 < D2, "D1 should be the faster (smaller) timescale than D2"
        self.D1 = D1
        self.D2 = D2

    def _ewma(self, x, D):
        """
        Compute EWMA with characteristic time D for each simulation path.

        x: array of shape (nsteps, nsims)
        D: decay parameter

        Returns: ewma array of same shape as x.
        """
        nsteps, nsims = x.shape
        ewma = np.zeros_like(x)

        # Exponential decay parameter: you can adjust the definition if needed
        lam = np.exp(-1.0 / D)         # decay per step
        one_minus_lam = 1.0 - lam

        # initialize with first observation
        ewma[0, :] = x[0, :]

        for t in range(1, nsteps):
            ewma[t, :] = lam * ewma[t-1, :] + one_minus_lam * x[t, :]

        return ewma

    def compute_signal(self, S):
        """
        Compute trading signal based on the difference between
        fast and slow EWMA of the price (or return) series S.

        S: array of shape (nsteps, nsims)

        Returns:
            signal       : np.sign(fast_ewma - slow_ewma)  (same shape as S)
            fast_ewma    : EWMA with D1
            slow_ewma    : EWMA with D2
        """
        fast_ewma = self._ewma(S, self.D1)
        slow_ewma = self._ewma(S, self.D2)

        # Raw difference
        diff = fast_ewma - slow_ewma

        # Signal: +1 long, -1 short, 0 flat
        signal = diff[-1,:]

        return signal, fast_ewma, slow_ewma