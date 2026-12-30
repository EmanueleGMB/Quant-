# Pricing di una call europea: Monte Carlo vs Quantum Amplitude Estimation (PennyLane)

Progetto didattico. Confronta il Monte Carlo classico con la Quantum Amplitude Estimation (QAE) simulata con PennyLane.

## Parametri
S0=100, K=100, T=1, r=0.03, sigma=0.2. Prezzo Black-Scholes di riferimento: 9,4134.

## Metodo
1. Discretizzazione: griglia di N=2**n livelli di prezzo lognormali, equidistanti in z (variabile normale standard), con z limitato a [-L, L], L=4.
2. Caricamento della distribuzione su n qubit.
3. Payoff normalizzato (diviso per un massimo scelto) codificato nella probabilita' p di misurare 1 su un qubit ausiliario.
4. Prezzo = p x payoff massimo x fattore di attualizzazione exp(-rT).
5. QAE: amplificazione coerente (operatore di Grover Q) per stimare p.

## Risultati
| Verifica | Risultato |
|---|---|
| Prezzo griglia/circuito, n=5 | 9,4235 |
| Prezzo griglia/circuito, n=6 | 9,4062 |
| Differenza circuito - griglia | circa 0 |
| Riferimento Black-Scholes | 9,4134 |
| Probabilita' dopo k=0..4 applicazioni di Q | 0,0777; 0,5618; 0,9751; 0,8438; 0,3185 |

Confronto simulato degli errori (seed 7):
| Chiamate al payoff | Errore Monte Carlo | Errore QAE |
|---|---|---|
| 100 | 3,10 | 3,17 |
| 26.200 | 0,2014 | 0,0212 |

## Cosa dimostra
- Il circuito riproduce correttamente la griglia (differenza circa 0): l'errore residuo verso Black-Scholes e' solo discretizzazione e diminuisce aumentando n.
- L'errore del Monte Carlo scala come 1/radice(N); quello della QAE come 1/M (M = numero di chiamate all'oracolo).
- A pochi campioni i due metodi sono equivalenti; con molte chiamate la QAE e' circa 10 volte piu' precisa nel test simulato.

## Limiti
- Vantaggio quadratico teorico, non dimostrato su hardware: servono circuiti profondi, caricamento della distribuzione costoso e qubit a basso rumore.
- La call europea ha formula chiusa: e' qui solo come banco di prova. L'interesse reale e' per VaR e derivati senza formula.
- Simulazione ideale, senza rumore; il confronto conta le chiamate, non il tempo.
- Bug corretto: versione iniziale con livelli equidistanti nel prezzo convergeva a circa 11,81.
- Nota: i valori numerici vanno riprodotti rieseguendo `step5_payoff.py` prima di citarli come verificati.
