"""
Monte Carlo, step by step, on the morning commute.

The story
---------
Every morning you go from Home to Work. Reward = minus the minutes, gamma = 1.
  * Home: walk to the stop (-5).
  * Stop: wait for the bus there (-2). The bus is there with chance 0.8 -> Bus, else -> Wait.
          Or take the bike instead (-2) -> Bike.
  * Wait: 10 more minutes (-10). The bus has come with chance 0.5 -> Bus, else stay in Wait.
  * Bus:  ride (-20). With chance 0.05 there is a traffic jam (-80).
  * Bike: ride (-25).
The policy is fixed: ALWAYS TAKE THE BUS. So Bike is never visited.

Monte Carlo does not look at P. It only RUNS episodes and averages returns.
We keep P here for two reasons: to simulate the mornings, and to compute the true
values (policy evaluation, as in H3) so that you can see how far Monte Carlo is off.

Run:  python3 monte_carlo.py
Only the Python standard library is used, so every line can be read and changed.
The same format works for your own MDP: P[state][action] = [(probability, next_state, reward), ...].
"""
import math
import random
import statistics

# =============================================================================
# PART 1. The model and the policy
# =============================================================================
# A next_state that is NOT a key of P is terminal (its value is 0).

def commute(p_bus_there=0.8, p_bus_comes=0.5, p_jam=0.05):
    return {
        "Home": {"Walk": [(1.0, "Stop", -5)]},
        "Stop": {"Bus":  [(p_bus_there, "Bus", -2), (1 - p_bus_there, "Wait", -2)],
                 "Bike": [(1.0, "Bike", -2)]},
        "Wait": {"Wait": [(p_bus_comes, "Bus", -10), (1 - p_bus_comes, "Wait", -10)]},
        "Bus":  {"Ride": [(1 - p_jam, "Work", -20), (p_jam, "Work", -80)]},
        "Bike": {"Ride": [(1.0, "Work", -25)]},
    }

POLICY = {"Home": "Walk", "Stop": "Bus", "Wait": "Wait", "Bus": "Ride", "Bike": "Ride"}
START = "Home"
GAMMA = 1.0


def true_values(P, policy, gamma, theta=1e-10):
    """Iterative policy evaluation (needs the model). Only used to check Monte Carlo."""
    V = {s: 0.0 for s in P}
    while True:
        delta = 0.0
        for s in P:
            v = sum(p * (r + gamma * V.get(s2, 0.0)) for p, s2, r in P[s][policy[s]])
            delta = max(delta, abs(v - V[s]))
            V[s] = v
        if delta < theta:
            return V

# =============================================================================
# PART 2. Monte Carlo: run an episode, compute returns backwards, average
# =============================================================================

def run_episode(P, policy, start, rng, max_steps=10_000):
    """Act with the policy until a terminal state. Returns [(state, action, reward), ...]."""
    s, episode = start, []
    while s in P and len(episode) < max_steps:
        a = policy[s]
        outcomes = P[s][a]
        p, s2, r = rng.choices(outcomes, weights=[o[0] for o in outcomes])[0]
        episode.append((s, a, r))
        s = s2
    return episode


def first_visit_returns(episode, gamma):
    """Return {state: G} for the FIRST visit of every state in the episode."""
    G, first = 0.0, {}
    for s, a, r in reversed(episode):      # backwards: G_t = R_{t+1} + gamma * G_{t+1}
        G = r + gamma * G
        first[s] = G                       # overwritten until the earliest visit remains
    return first


def mc_estimate(P, policy, start, gamma, episodes, rng):
    """All first-visit returns per state, from `episodes` episodes."""
    returns = {s: [] for s in P}
    for _ in range(episodes):
        for s, G in first_visit_returns(run_episode(P, policy, start, rng), gamma).items():
            returns[s].append(G)
    return returns


def mean_and_ci(xs):
    """Sample mean and 95% half-width 1.96 * SD / sqrt(n). None if fewer than 2 returns."""
    if len(xs) < 2:
        return None
    return statistics.mean(xs), 1.96 * statistics.stdev(xs) / math.sqrt(len(xs))


def mc_with_step_size(P, policy, start, gamma, episodes, alpha, rng, v0=0.0):
    """V <- V + alpha (G - V). alpha = None means 1/N(s), counted PER STATE."""
    V = {s: v0 for s in P}
    N = {s: 0 for s in P}
    for _ in range(episodes):
        for s, G in first_visit_returns(run_episode(P, policy, start, rng), gamma).items():
            N[s] += 1
            step = 1 / N[s] if alpha is None else alpha
            V[s] += step * (G - V[s])
    return V, N

# =============================================================================
# PART 3. Old data: the printer (a log made by another policy)
# =============================================================================
# Each minute: Retry (the job prints with chance 1/2, the episode ends) or Wait (nothing happens).
# Every minute costs -1. Your policy pi: always Retry. The log was made by b: Retry or Wait, 1/2 each.

PRINTER = {"Job": {"Retry": [(0.5, "Done", -1), (0.5, "Job", -1)],
                   "Wait":  [(1.0, "Job", -1)]}}


def printer_log(n, rng, p_retry_b=0.5):
    log = []
    for _ in range(n):
        episode = []
        while True:
            a = "Retry" if rng.random() < p_retry_b else "Wait"
            done = a == "Retry" and rng.random() < 0.5
            episode.append(("Job", a, -1))
            if done:
                break
        log.append(episode)
    return log

# =============================================================================
# Run it
# =============================================================================
if __name__ == "__main__":
    rng = random.Random(2026)
    P = commute()
    V = true_values(P, POLICY, GAMMA)
    print("True values (from the model, for checking only):",
          ", ".join(f"{s} {V[s]:.1f}" for s in P), "(Bike is never visited)")

    print("\nSTEP 1. One morning, returns computed backwards")
    ep = run_episode(P, POLICY, START, rng)
    print("  episode:", ", ".join(f"{s} {r:+d}" for s, a, r in ep))
    print("  first-visit returns:", first_visit_returns(ep, GAMMA))

    print("\nSTEP 2. First-visit Monte Carlo with a 95% interval")
    for n in (10, 100, 1000):
        R = mc_estimate(P, POLICY, START, GAMMA, n, rng)
        row = []
        for s in P:
            mc = mean_and_ci(R[s])
            row.append(f"{s} {mc[0]:6.1f} ±{mc[1]:4.1f}" if mc else f"{s}   (no data)")
        print(f"  {n:5} mornings: " + " | ".join(row))

    print("\nSTEP 3. Hard and easy states (10,000 mornings)")
    n = 10_000
    R = mc_estimate(P, POLICY, START, GAMMA, n, rng)
    print(f"  {'state':5} {'visited':>8} {'SD':>6} {'mornings for ±1 min':>20}")
    for s in P:
        if len(R[s]) < 2:
            print(f"  {s:5} {'never':>8}")
            continue
        visit_rate = len(R[s]) / n
        sd = statistics.stdev(R[s])
        print(f"  {s:5} {visit_rate:8.2f} {sd:6.1f} {(1.96 * sd) ** 2 / visit_rate:20.0f}")

    print("\nSTEP 4. One step size for all states? Mean error after 100 mornings (100 runs, start V = 0)")
    for alpha in (0.5, 0.05, None):
        err = {s: 0.0 for s in ("Bus", "Wait", "Home")}
        runs = 100
        for _ in range(runs):
            Vmc, _ = mc_with_step_size(P, POLICY, START, GAMMA, 100, alpha, rng)
            for s in err:
                err[s] += abs(Vmc[s] - V[s]) / runs
        name = "1/N(s)" if alpha is None else f"{alpha}"
        print(f"  alpha {name:7}: " + "  ".join(f"{s} {e:5.1f}" for s, e in err.items()))

    print("\nSTEP 5. Old data: the printer log made by b (Retry half the time). True V_pi = -2")
    log = printer_log(10_000, rng)
    G = [-len(e) for e in log]                                  # gamma = 1, -1 per minute
    match = [all(a == "Retry" for _, a, _ in e) for e in log]
    kept = [g for g, m in zip(G, match) if m]
    w = [2.0 ** len(e) if m else 0.0 for e, m in zip(log, match)]  # pi/b = 1/(1/2) per minute
    print(f"  plain MC on the log          : {statistics.mean(G):6.2f}")
    print(f"  keep only all-Retry episodes : {statistics.mean(kept):6.2f}  ({len(kept) / len(log):.0%} kept)")
    print(f"  re-weighted (weight 2^k)     : {sum(wi * g for wi, g in zip(w, G)) / len(G):6.2f}"
          f"  (largest weight {max(w):.0f})")
