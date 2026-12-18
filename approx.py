import itertools
import numpy as np


def compute_NS4(credal_set, K_gambles):
    """Vectorized computation of NS_4."""
    expectations = credal_set @ K_gambles.T  # Shape: (num_points, K)
    lower = np.min(expectations, axis=0)
    upper = np.max(expectations, axis=0)
    return np.mean(upper - lower)


def generate_random_credal_set(n, num_ext, K_gambles, max_attempts=2000):
    """
    Generates a credal set with `num_ext` extreme points in dimension `n`,
    where every point maximizes the expectation of at least one gamble in K_gambles.
    """
    ext_P = np.random.dirichlet(np.full(n, 0.5), size=num_ext)

    for _ in range(max_attempts):
        expectations = ext_P @ K_gambles.T  # Shape: (num_ext, K)
        maximizers = np.unique(np.argmax(expectations, axis=0))

        if len(maximizers) == num_ext:
            return ext_P

        is_extreme = np.zeros(num_ext, dtype=bool)
        is_extreme[maximizers] = True
        num_missing = num_ext - len(maximizers)
        ext_P[~is_extreme] = np.random.dirichlet(np.full(n, 2), size=num_missing)

    raise RuntimeError(
        f"Could not find {num_ext} extreme points after {max_attempts} attempts. "
        "Try increasing K or decreasing the Dirichlet alpha parameter."
    )


def initialize_P_prime(n, L, ext_P, K_gambles):
    """
    Initializes P' with L extreme points:
    - First n points: degenerate probabilities (one-hot vectors).
    - Remaining (L - n) points: iteratively selected from ext_P by choosing
      the point that maximizes the most gambles in the remaining set K,
      removing those gambles (K <- K - H), and repeating.
    The original K_gambles array is left unchanged.
    """
    if L < n:
        raise ValueError(f"L ({L}) must be at least n ({n}).")

    base_points = np.eye(n, dtype=float)
    num_extra = L - n
    if num_extra == 0:
        return base_points

    ext_P = np.asarray(ext_P, dtype=float)
    K_gambles = np.asarray(K_gambles, dtype=float)
    num_ext = ext_P.shape[0]

    if num_extra > num_ext:
        raise ValueError(
            f"Cannot select {num_extra} points from ext_P; "
            f"ext_P only has {num_ext} points."
        )

    expectations = ext_P @ K_gambles.T  # Shape: (num_ext, K)
    available_points = np.ones(num_ext, dtype=bool)
    active_gambles = np.ones(K_gambles.shape[0], dtype=bool)
    selected_indices = []

    for _ in range(num_extra):
        available_idx = np.flatnonzero(available_points)
        active_idx = np.flatnonzero(active_gambles)

        if active_idx.size == 0:
            # Fallback if all gambles in K have been exhausted
            winner_idx = available_idx[0]
        else:
            sub_exp = expectations[np.ix_(available_idx, active_idx)]
            best_local = np.argmax(sub_exp, axis=0)
            counts = np.bincount(best_local, minlength=available_idx.size)
            winner_local = int(np.argmax(counts))
            winner_idx = available_idx[winner_local]

            # Update K <- K - H (remove gambles maximized by winner_idx)
            H_indices = active_idx[best_local == winner_local]
            active_gambles[H_indices] = False

        available_points[winner_idx] = False
        selected_indices.append(winner_idx)

    extra_points = ext_P[selected_indices]
    return np.vstack([base_points, extra_points])


def approximate_credal_set(K_gambles, ext_P, L=None, epsilon=0.01, max_iter=1000):
    """
    Generalized and vectorized version of Method 1.
    Approximates ext_P by a credal set P' with L extreme points (defaults to L = n),
    modifying only the n base points while keeping the (L - n) selected points fixed.
    """
    ext_P = np.asarray(ext_P, dtype=float)
    K_gambles = np.asarray(K_gambles, dtype=float)
    n = K_gambles.shape[1]
    if L is None:
        L = n

    orig_exp = ext_P @ K_gambles.T
    orig_lower = np.min(orig_exp, axis=0)
    orig_upper = np.max(orig_exp, axis=0)

    ext_P_prime = initialize_P_prime(n, L, ext_P, K_gambles)
    prime_exp = ext_P_prime @ K_gambles.T

    current_ns4 = np.mean(np.max(prime_exp, axis=0) - np.min(prime_exp, axis=0))
    changed = True
    iterations = 0

    while changed and iterations < max_iter:
        changed = False
        iterations += 1

        # Only modify the first n points (base_points)
        for p_idx in range(n):
            p = ext_P_prime[p_idx]

            other_exp = np.delete(prime_exp, p_idx, axis=0)
            other_min = np.min(other_exp, axis=0)
            other_max = np.max(other_exp, axis=0)

            for i in range(n):
                if p[i] <= 0:
                    continue
                transfer = min(p[i], epsilon)
                for j in range(n):
                    if i == j:
                        continue

                    p_new_exp = prime_exp[p_idx] + transfer * (K_gambles[:, j] - K_gambles[:, i])
                    new_lower = np.minimum(other_min, p_new_exp)
                    new_upper = np.maximum(other_max, p_new_exp)

                    if np.all(orig_lower >= new_lower - 1e-9) and np.all(orig_upper <= new_upper + 1e-9):
                        new_ns4 = np.mean(new_upper - new_lower)
                        if new_ns4 < current_ns4 - 1e-9:
                            ext_P_prime[p_idx, i] -= transfer
                            ext_P_prime[p_idx, j] += transfer
                            prime_exp[p_idx] = p_new_exp
                            current_ns4 = new_ns4
                            changed = True
                            break
                if changed:
                    break
            if changed:
                break

    return ext_P_prime, current_ns4

def approximate_credal_set_M_permutations(K_gambles, ext_P, L=None, M=10, epsilon=0.01):
    """
    Generalized and vectorized version of Method 2.
    Runs M times using random permutations of only the n base points in P',
    keeping the (L - n) selected points fixed.
    """
    ext_P = np.asarray(ext_P, dtype=float)
    K_gambles = np.asarray(K_gambles, dtype=float)
    n = K_gambles.shape[1]
    if L is None:
        L = n

    orig_exp = ext_P @ K_gambles.T
    orig_lower = np.min(orig_exp, axis=0)
    orig_upper = np.max(orig_exp, axis=0)

    initial_P_prime = initialize_P_prime(n, L, ext_P, K_gambles)

    best_overall_P_prime = None
    best_overall_ns4 = float("inf")

    for _ in range(M):
        ext_P_prime = initial_P_prime.copy()
        prime_exp = ext_P_prime @ K_gambles.T
        current_ns4 = np.mean(np.max(prime_exp, axis=0) - np.min(prime_exp, axis=0))

        # Only permute and modify the first n points (base_points)
        permutation = np.random.permutation(n)

        for p_idx in permutation:
            other_exp = np.delete(prime_exp, p_idx, axis=0)
            other_min = np.min(other_exp, axis=0)
            other_max = np.max(other_exp, axis=0)

            point_improved = True
            while point_improved:
                point_improved = False
                p = ext_P_prime[p_idx]

                for i in range(n):
                    if p[i] <= 0:
                        continue
                    transfer = min(p[i], epsilon)
                    for j in range(n):
                        if i == j:
                            continue

                        p_new_exp = prime_exp[p_idx] + transfer * (K_gambles[:, j] - K_gambles[:, i])
                        new_lower = np.minimum(other_min, p_new_exp)
                        new_upper = np.maximum(other_max, p_new_exp)

                        if np.all(orig_lower >= new_lower - 1e-9) and np.all(orig_upper <= new_upper + 1e-9):
                            new_ns4 = np.mean(new_upper - new_lower)
                            if new_ns4 < current_ns4 - 1e-9:
                                ext_P_prime[p_idx, i] -= transfer
                                ext_P_prime[p_idx, j] += transfer
                                prime_exp[p_idx] = p_new_exp
                                current_ns4 = new_ns4
                                point_improved = True
                                break
                    if point_improved:
                        break

        if current_ns4 < best_overall_ns4:
            best_overall_ns4 = current_ns4
            best_overall_P_prime = ext_P_prime.copy()

    return best_overall_P_prime, best_overall_ns4

# =====================================================================
# EXPERIMENT 0: Original example from approx.py (n=3)
# =====================================================================
def run_experiment_0():
    print("--- EXPERIMENT 0: Original Example (n=3) ---")
    K = 10000
    n = 3
    np.random.seed(42)
    shared_K_gambles = np.random.uniform(0, 1, size=(K, n))

    ext_P = [[0.6, 0.3, 0.1], [0.3, 0.6, 0.1], [0.1, 0.3, 0.6]]

    P_prime, final_ns4 = approximate_credal_set(shared_K_gambles, ext_P)
    print("Approximated P', Method 1:\n", P_prime)
    print("Final NS_4:", final_ns4)

    P_prime2, final_ns4_2 = approximate_credal_set_M_permutations(shared_K_gambles, ext_P=ext_P, M=10)
    print("\nApproximated P', Method 2:\n", P_prime2)
    print("Final NS_4:", final_ns4_2)


# =====================================================================
# EXPERIMENT 1: Approximation Quality across L = [10, 15, 20, 25]
# =====================================================================
def run_experiment_1(num_trials=10, n=10, num_ext=30, K=2000, L_values=(10, 15, 20, 25), M=100, epsilon=0.01):
    diffs_method1 = {L: [] for L in L_values}
    diffs_method2 = {L: [] for L in L_values}

    K_gambles = np.random.uniform(0, 1, size=(K, n))

    for trial in range(num_trials):
        ext_P = generate_random_credal_set(n, num_ext, K_gambles)
        ns4_orig = compute_NS4(ext_P, K_gambles)

        for L in L_values:
            # Method 1 (Greedy) with L extreme points in P'
            _, ns4_m1 = approximate_credal_set(K_gambles, ext_P, L=L, epsilon=epsilon)
            diffs_method1[L].append(ns4_m1 - ns4_orig)

            # Method 2 (M-Permutations) with L extreme points in P' and fixed M
            _, ns4_m2 = approximate_credal_set_M_permutations(K_gambles, ext_P, L=L, M=M, epsilon=epsilon)
            diffs_method2[L].append(ns4_m2 - ns4_orig)

        print(f"[Exp 1] Trial {trial + 1}/{num_trials} done.")

    print(f"\n--- EXPERIMENT 1 RESULTS: NS4(approx) - NS4(original) (M={M}) ---")
    for L in L_values:
        v1 = diffs_method1[L]
        v2 = diffs_method2[L]
        print(
            f"L = {L:<2} | Method 1 (Greedy): Mean = {np.mean(v1):.6f}, Std = {np.std(v1, ddof=1):.6f} | "
            f"Method 2 (M-Perm): Mean = {np.mean(v2):.6f}, Std = {np.std(v2, ddof=1):.6f}"
        )


# =====================================================================
# EXPERIMENT 2: Sensitivity to changing K_gambles
# =====================================================================
def run_experiment_2(num_trials=10, n=10, num_ext=30, K=2000, M=100, epsilon=0.01):
    sens_method1 = []
    sens_method2 = []

    for trial in range(num_trials):
        K_gambles_1 = np.random.uniform(0, 1, size=(K, n))
        K_gambles_2 = np.random.uniform(0, 1, size=(K, n))
        K_combined = np.vstack([K_gambles_1, K_gambles_2])

        ext_P = generate_random_credal_set(n, num_ext, K_combined)

        # Method 1 approximations with the two different gamble sets
        P1_m1, _ = approximate_credal_set(K_gambles_1, ext_P, L=n, epsilon=epsilon)
        P2_m1, _ = approximate_credal_set(K_gambles_2, ext_P, L=n, epsilon=epsilon)

        max_exp_P1_m1 = np.max(P1_m1 @ K_combined.T, axis=0)
        max_exp_P2_m1 = np.max(P2_m1 @ K_combined.T, axis=0)
        sens_method1.append(np.mean(np.abs(max_exp_P1_m1 - max_exp_P2_m1)))

        # Method 2 approximations with the two different gamble sets
        P1_m2, _ = approximate_credal_set_M_permutations(K_gambles_1, ext_P, L=n, M=M, epsilon=epsilon)
        P2_m2, _ = approximate_credal_set_M_permutations(K_gambles_2, ext_P, L=n, M=M, epsilon=epsilon)

        max_exp_P1_m2 = np.max(P1_m2 @ K_combined.T, axis=0)
        max_exp_P2_m2 = np.max(P2_m2 @ K_combined.T, axis=0)
        sens_method2.append(np.mean(np.abs(max_exp_P1_m2 - max_exp_P2_m2)))

        print(f"[Exp 2] Trial {trial + 1}/{num_trials} done.")

    print("\n--- EXPERIMENT 2 RESULTS: Avg |max E_P1(f) - max E_P2(f)| on K_combined ---")
    print(f"Method 1 (Greedy):         Mean = {np.mean(sens_method1):.6f}, Std = {np.std(sens_method1, ddof=1):.6f}")
    print(f"Method 2 (M-Permutations): Mean = {np.mean(sens_method2):.6f}, Std = {np.std(sens_method2, ddof=1):.6f}")


if __name__ == "__main__":
    run_experiment_0()
    print("\n" + "=" * 85 + "\n")

    np.random.seed(42)
    run_experiment_1(num_trials=30, n=10, num_ext=30, K=5000, L_values=(10, 15, 20, 25), M=10, epsilon=0.01)
    run_experiment_1(num_trials=30, n=5, num_ext=30, K=5000, L_values=(10, 15, 20, 25), M=10, epsilon=0.01)

    print("\n" + "=" * 85 + "\n")

    run_experiment_2(num_trials=30, n=10, num_ext=30, K=5000, M=10, epsilon=0.01)
    run_experiment_2(num_trials=30, n=5, num_ext=30, K=5000, M=10, epsilon=0.01)