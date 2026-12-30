import numpy as np
import pennylane as qml
from scipy.stats import norm

# --- Parametri dell'opzione ---
S0, K, T, r, sig = 100, 100, 1.0, 0.03, 0.2

# --- Parametri del circuito ---
n = 6          # numero di qubit per i prezzi
L = 4          # ampiezza dell'intervallo in deviazioni standard
N = 2**n       # numero di livelli di prezzo

# --- Prezzo esatto (Black-Scholes) ---
mu = np.log(S0) + (r - 0.5*sig**2)*T
sd = sig*np.sqrt(T)
d1 = (np.log(S0/K) + (r + 0.5*sig**2)*T) / sd
d2 = d1 - sd
bs_price = S0*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)

# --- Griglia di livelli equidistanti in z ---
z = np.linspace(-L, L, N)
prices = np.exp(mu + sd*z)

# --- Probabilita' e ampiezze ---
probs = norm.pdf(z)
probs = probs / probs.sum()
amps = np.sqrt(probs)

# --- Payoff normalizzato tra 0 e 1 ---
payoff = np.maximum(prices - K, 0)
max_payoff = payoff.max()
f = payoff / max_payoff

# --- Controllo classico sulla griglia (senza circuito) ---
classical_grid_price = np.exp(-r*T) * np.sum(probs * payoff)

# --- Circuito quantistico ---
anc = n
dev = qml.device("default.qubit", wires=n + 1)

@qml.qnode(dev)
def circuit():
    qml.StatePrep(amps, wires=range(n))
    for i in range(N):
        if f[i] > 0:
            bits = [int(b) for b in format(i, f"0{n}b")]
            angle = 2*np.arcsin(np.sqrt(f[i]))
            qml.ctrl(qml.RY, control=list(range(n)), control_values=bits)(angle, wires=anc)
    return qml.probs(wires=anc)

p1 = circuit()[1]
quantum_price = np.exp(-r*T) * p1 * max_payoff

print("Black-Scholes:            ", round(bs_price, 4))
print("Prezzo sulla griglia:     ", round(classical_grid_price, 4))
print("Prezzo dal circuito:      ", round(quantum_price, 4))
print("Differenza circuito-griglia:", round(quantum_price - classical_grid_price, 8))

all_wires = list(range(n + 1))

def A():
    qml.MottonenStatePreparation(amps, wires=range(n))
    for i in range(N):
        if f[i] > 0:
            bits = [int(b) for b in format(i, f"0{n}b")]
            angle = 2*np.arcsin(np.sqrt(f[i]))
            qml.ctrl(qml.RY, control=list(range(n)), control_values=bits)(angle, wires=anc)

def grover_Q():
    qml.PauliZ(wires=anc)
    qml.adjoint(A)()
    qml.FlipSign([0]*(n + 1), wires=all_wires)
    A()

@qml.qnode(dev)
def amplified(k):
    A()
    for _ in range(k):
        grover_Q()
    return qml.probs(wires=anc)

theta = np.arcsin(np.sqrt(p1))
for k in range(5):
    sim = amplified(k)[1]
    teo = np.sin((2*k + 1)*theta)**2
    print(k, round(sim, 4), round(teo, 4))

    rng = np.random.default_rng(7)
theta = np.arcsin(np.sqrt(p1))
disc = np.exp(-r*T) * max_payoff
grid_price = disc * p1
ths = np.linspace(1e-4, np.pi/2 - 1e-4, 20001)

def mlae(ks, shots):
    ll = np.zeros_like(ths)
    for k in ks:
        pk_true = np.sin((2*k + 1)*theta)**2
        h = rng.binomial(shots, pk_true)
        pk = np.clip(np.sin((2*k + 1)*ths)**2, 1e-12, 1 - 1e-12)
        ll += h*np.log(pk) + (shots - h)*np.log(1 - pk)
    return ths[ll.argmax()]

print("chiamate  errore_classico  errore_amplificato")
for m in range(0, 8):
    ks = [0] + [2**j for j in range(m)]
    shots = 100
    calls = sum(shots*(2*k + 1) for k in ks)
    qe, ce = [], []
    for _ in range(300):
        t = mlae(ks, shots)
        qe.append(disc*np.sin(t)**2 - grid_price)
        pc = rng.binomial(calls, p1)/calls
        ce.append(disc*pc - grid_price)
    print(calls, round(np.sqrt(np.mean(np.square(ce))), 4), round(np.sqrt(np.mean(np.square(qe))), 4))