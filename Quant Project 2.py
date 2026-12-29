"""Stress test di un portafoglio di opzioni europee con Black-Scholes-Merton.

Calcola prezzi, Greeks, griglia di scenari (prezzo x volatilita'),
approssimazione delta-gamma-vega e relativo errore.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

R, Q, MULT = 0.03, 0.0, 100
S0, SIG0 = 100.0, 0.60

PORTFOLIO = [
    dict(kind="call", K=100, T=1.5, qty=+1),
    dict(kind="put",  K=95,  T=0.5, qty=+1),
    dict(kind="put",  K=85,  T=0.5, qty=-1),
]
SHOCKS = [-0.30, -0.20, -0.10, 0.0, 0.10, 0.20, 0.30]
VOL_SHOCKS = [-0.15, -0.05, 0.0, 0.05, 0.15]


def d1d2(S, K, T, r, q, sig):
    d1 = (np.log(S / K) + (r - q + 0.5 * sig**2) * T) / (sig * np.sqrt(T))
    return d1, d1 - sig * np.sqrt(T)


def bs(S, K, T, r, q, sig, kind):
    d1, d2 = d1d2(S, K, T, r, q, sig)
    if kind == "call":
        return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)


def greeks(S, K, T, r, q, sig, kind):
    """Delta, gamma, vega (per 1 punto di vol), theta (per giorno)."""
    d1, d2 = d1d2(S, K, T, r, q, sig)
    pdf, eq, er = norm.pdf(d1), np.exp(-q * T), np.exp(-r * T)
    gamma = eq * pdf / (S * sig * np.sqrt(T))
    vega = S * eq * pdf * np.sqrt(T) / 100
    common = -S * eq * pdf * sig / (2 * np.sqrt(T))
    if kind == "call":
        delta = eq * norm.cdf(d1)
        theta = (common - r * K * er * norm.cdf(d2) + q * S * eq * norm.cdf(d1)) / 365
    else:
        delta = -eq * norm.cdf(-d1)
        theta = (common + r * K * er * norm.cdf(-d2) - q * S * eq * norm.cdf(-d1)) / 365
    return dict(delta=delta, gamma=gamma, vega=vega, theta=theta)


def portfolio_value(S, sig, dt=0.0):
    total = 0.0
    for p in PORTFOLIO:
        T = max(p["T"] - dt, 1e-6)
        total += p["qty"] * MULT * bs(S, p["K"], T, R, Q, sig, p["kind"])
    return total


def portfolio_greeks():
    tot = dict(delta=0.0, gamma=0.0, vega=0.0, theta=0.0)
    for p in PORTFOLIO:
        g = greeks(S0, p["K"], p["T"], R, Q, SIG0, p["kind"])
        for k in tot:
            tot[k] += p["qty"] * MULT * g[k]
    return tot


def full_revaluation_grid(base):
    data = [[portfolio_value(S0 * (1 + s), SIG0 + v) - base for s in SHOCKS]
            for v in VOL_SHOCKS]
    return pd.DataFrame(data,
                        index=[f"IV {v:+.0%}" for v in VOL_SHOCKS],
                        columns=[f"S {s:+.0%}" for s in SHOCKS])


def greeks_approx_grid(g, like):
    data = [[g["delta"] * (S0 * s) + 0.5 * g["gamma"] * (S0 * s) ** 2 + g["vega"] * (v * 100)
             for s in SHOCKS] for v in VOL_SHOCKS]
    return pd.DataFrame(data, index=like.index, columns=like.columns)


def heatmap(df, title, path):
    lim = abs(df.values).max()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    im = ax.imshow(df.values, cmap="RdYlGn", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(df.shape[1])); ax.set_xticklabels(df.columns)
    ax.set_yticks(range(df.shape[0])); ax.set_yticklabels(df.index)
    for i in range(df.shape[0]):
        for j in range(df.shape[1]):
            ax.text(j, i, f"{df.values[i, j]:.0f}", ha="center", va="center", fontsize=8)
    ax.set_title(title); fig.colorbar(im, ax=ax)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def time_decay_plot(base, path):
    prices = np.linspace(60, 140, 200)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for dt, label in [(0, "oggi"), (0.25, "+3 mesi"), (0.5, "+6 mesi")]:
        ax.plot(prices, [portfolio_value(s, SIG0, dt) - base for s in prices], label=label)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("Prezzo sottostante"); ax.set_ylabel("P&L")
    ax.set_title("P&L al variare del prezzo e del tempo"); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    c = bs(100, 100, 1.5, R, Q, 0.6, "call")
    p = bs(100, 100, 1.5, R, Q, 0.6, "put")
    parity = c - p - (100 * np.exp(-Q * 1.5) - 100 * np.exp(-R * 1.5))
    assert abs(parity) < 1e-9, "Put-call parity violata"

    base = portfolio_value(S0, SIG0)
    g = portfolio_greeks()
    print(f"Valore portafoglio: {base:.2f}")
    print({k: round(v, 2) for k, v in g.items()})

    full = full_revaluation_grid(base)
    approx = greeks_approx_grid(g, full)
    err = approx - full
    print("\nP&L (rivalutazione completa):\n", full.round(0))
    print("\nErrore approssimazione Greeks:\n", err.round(0))

    full.to_csv("stress_grid.csv")
    heatmap(full, "P&L stress: prezzo x volatilita'", "stress_heatmap.png")
    heatmap(err, "Errore approssimazione delta-gamma-vega", "approx_error.png")
    time_decay_plot(base, "time_decay.png")


if __name__ == "__main__":
    main()