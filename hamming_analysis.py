"""Analytical Hamming (7,4) / BSC example for Shannon observables.

Running this script regenerates the two analytical panels from Fig. 2 of the
paper: the average degrees of redundancy and vulnerability, and the underlying
mutual-information terms, over channel error probabilities epsilon in [0, 0.5].
"""

from __future__ import annotations

from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


TARGET_IDX = 2
NUM_BITS = 7
EPSILON_MAX = 0.5
EPSILON_STEP = 0.005
OUTPUT_DIR = Path("figures")
RV_FIG_STEM = "figure_invariants_rv_eps_leq_0p5"
MI_FIG_STEM = "figure_all_mi_terms_eps_leq_0p5"
PANEL_FIGSIZE = (10.5, 7.2)


def binary_entropy(p: np.ndarray) -> np.ndarray:
    """Binary entropy in bits."""
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    return -p * np.log2(p) - (1.0 - p) * np.log2(1.0 - p)


def encode_hamming(message_bits: tuple[int, int, int, int]) -> np.ndarray:
    """Encode message bits (x3, x5, x6, x7) as a systematic Hamming (7,4) word."""
    x3, x5, x6, x7 = message_bits
    x1 = x3 ^ x5 ^ x7
    x2 = x3 ^ x6 ^ x7
    x4 = x5 ^ x6 ^ x7
    return np.array([x1, x2, x3, x4, x5, x6, x7], dtype=int)


def generate_codewords() -> tuple[np.ndarray, np.ndarray]:
    """Return codewords split by the target bit Y = C_3."""
    messages = list(product([0, 1], repeat=4))
    codewords = np.array([encode_hamming(message) for message in messages])
    codewords_y0 = codewords[codewords[:, TARGET_IDX] == 0]
    codewords_y1 = codewords[codewords[:, TARGET_IDX] == 1]
    return codewords_y0, codewords_y1


def generate_received_words() -> np.ndarray:
    """Return all 2^7 possible received source words X."""
    return np.array(list(product([0, 1], repeat=NUM_BITS)), dtype=int)


def hamming_distances(received_words: np.ndarray, codewords: np.ndarray) -> np.ndarray:
    """Distances from every received word to every codeword."""
    differences = received_words[:, np.newaxis, :] ^ codewords[np.newaxis, :, :]
    return differences.sum(axis=2)


def conditional_entropy_from_likelihoods(likelihood_y0: np.ndarray, likelihood_y1: np.ndarray) -> float:
    """Compute H(Y | observation) from P(observation | Y=0/1)."""
    observation_prob = 0.5 * (likelihood_y0 + likelihood_y1)
    denominator = likelihood_y0 + likelihood_y1
    with np.errstate(divide="ignore", invalid="ignore"):
        posterior_y1 = np.divide(likelihood_y1, denominator)
    posterior_y1 = np.nan_to_num(posterior_y1, nan=0.5)
    return float(np.sum(observation_prob * binary_entropy(posterior_y1)))


def compute_metrics_for_epsilon(
    epsilon: float,
    received_words: np.ndarray,
    distances_y0: np.ndarray,
    distances_y1: np.ndarray,
    packed_without_bit: list[np.ndarray],
) -> dict[str, float]:
    """Compute the Shannon-observable terms for one BSC error probability."""
    likelihood_y0 = (
        (epsilon**distances_y0) * ((1.0 - epsilon) ** (NUM_BITS - distances_y0))
    ).sum(axis=1) / 8.0
    likelihood_y1 = (
        (epsilon**distances_y1) * ((1.0 - epsilon) ** (NUM_BITS - distances_y1))
    ).sum(axis=1) / 8.0

    entropy_y_given_x = conditional_entropy_from_likelihoods(likelihood_y0, likelihood_y1)
    joint_mi = 1.0 - entropy_y_given_x

    result: dict[str, float] = {"eps": epsilon, "I_joint": joint_mi}
    if joint_mi < 1e-9:
        result.update({"R_bar": np.nan, "V_bar": np.nan})
        for bit_idx in range(NUM_BITS):
            result[f"MI_{bit_idx}"] = 0.0
            result[f"CMI_{bit_idx}"] = 0.0
        return result

    marginal_mi_sum = 0.0
    conditional_mi_sum = 0.0

    for bit_idx in range(NUM_BITS):
        bit_values = received_words[:, bit_idx]
        likelihood_y0_given_bit = np.bincount(bit_values, weights=likelihood_y0, minlength=2)
        likelihood_y1_given_bit = np.bincount(bit_values, weights=likelihood_y1, minlength=2)
        entropy_y_given_bit = conditional_entropy_from_likelihoods(
            likelihood_y0_given_bit, likelihood_y1_given_bit
        )
        marginal_mi = 1.0 - entropy_y_given_bit

        likelihood_y0_without_bit = np.bincount(
            packed_without_bit[bit_idx], weights=likelihood_y0, minlength=2 ** (NUM_BITS - 1)
        )
        likelihood_y1_without_bit = np.bincount(
            packed_without_bit[bit_idx], weights=likelihood_y1, minlength=2 ** (NUM_BITS - 1)
        )
        entropy_y_without_bit = conditional_entropy_from_likelihoods(
            likelihood_y0_without_bit, likelihood_y1_without_bit
        )
        conditional_mi = entropy_y_without_bit - entropy_y_given_x

        result[f"MI_{bit_idx}"] = marginal_mi
        result[f"CMI_{bit_idx}"] = conditional_mi
        marginal_mi_sum += marginal_mi
        conditional_mi_sum += conditional_mi

    result["R_bar"] = marginal_mi_sum / joint_mi
    result["V_bar"] = conditional_mi_sum / joint_mi
    return result


def compute_epsilon_sweep() -> dict[str, np.ndarray]:
    """Evaluate the analytical expressions on the paper figure epsilon grid."""
    codewords_y0, codewords_y1 = generate_codewords()
    received_words = generate_received_words()
    distances_y0 = hamming_distances(received_words, codewords_y0)
    distances_y1 = hamming_distances(received_words, codewords_y1)

    packed_without_bit = []
    for bit_idx in range(NUM_BITS):
        keep = np.arange(NUM_BITS) != bit_idx
        powers = 2 ** np.arange(NUM_BITS - 1)
        packed_without_bit.append(received_words[:, keep] @ powers)

    epsilon_values = np.arange(0.0, EPSILON_MAX + EPSILON_STEP, EPSILON_STEP)
    rows = [
        compute_metrics_for_epsilon(
            epsilon, received_words, distances_y0, distances_y1, packed_without_bit
        )
        for epsilon in epsilon_values
    ]

    return {key: np.array([row[key] for row in rows]) for key in rows[0]}


def save_figure(fig: plt.Figure, stem: str) -> None:
    """Save a figure as PDF and SVG."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    for suffix in ("pdf", "svg"):
        path = OUTPUT_DIR / f"{stem}.{suffix}"
        fig.savefig(path)
        print(f"Saved {path}")
    plt.close(fig)


def make_panel_figure() -> tuple[plt.Figure, plt.Axes]:
    """Create a paper-panel-sized figure with the original margins."""
    fig, ax = plt.subplots(figsize=PANEL_FIGSIZE)
    fig.subplots_adjust(left=0.15, right=0.98, bottom=0.20, top=0.82)
    return fig, ax


def configure_plot_style() -> None:
    """Set the style used for the paper panels."""
    plt.rcParams.update(
        {
            "font.size": 24,
            "axes.labelsize": 26,
            "axes.titlesize": 30,
            "legend.fontsize": 22,
            "xtick.labelsize": 22,
            "ytick.labelsize": 22,
            "lines.linewidth": 3.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
            "figure.autolayout": True,
        }
    )


def plot_redundancy_vulnerability(results: dict[str, np.ndarray]) -> None:
    """Plot average redundancy and vulnerability over epsilon."""
    fig, ax = make_panel_figure()
    ax.plot(
        results["eps"],
        results["R_bar"],
        label=r"$\bar{r}$ (Redundancy)",
        color="#1f77b4",
    )
    ax.plot(
        results["eps"],
        results["V_bar"],
        label=r"$\bar{v}$ (Vulnerability)",
        color="#d62728",
    )
    ax.set_title(r"$\bar{r}$ and $\bar{v}$ vs. Channel Error $\epsilon$")
    ax.set_xlabel(r"Error Probability $\epsilon$")
    ax.set_ylabel("Degree")
    ax.set_xlim(0.0, EPSILON_MAX)
    ax.legend(frameon=False, loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.3)
    save_figure(fig, RV_FIG_STEM)


def plot_mutual_information_terms(results: dict[str, np.ndarray]) -> None:
    """Plot the joint, marginal, and conditional mutual-information terms."""
    fig, ax = make_panel_figure()
    ax.plot(
        results["eps"],
        results["I_joint"],
        label=r"$I(X; Y)$ (Joint)",
        color="black",
        linewidth=3,
        alpha=0.8,
    )
    ax.plot(
        results["eps"],
        results["MI_0"],
        label=r"$I(X_i; Y)$ for $i \neq 3$",
        color="#1f77b4",
        linestyle="-",
        linewidth=2.5,
    )
    ax.plot(
        results["eps"],
        results[f"MI_{TARGET_IDX}"],
        label=r"$I(X_3; Y)$",
        color="#1f77b4",
        linestyle="--",
        linewidth=2.5,
    )
    ax.plot(
        results["eps"],
        results["CMI_0"],
        label=r"$I(X_i; Y \mid X_{-i})$ for $i \neq 3$",
        color="#d62728",
        linestyle="-",
        linewidth=2.5,
    )
    ax.plot(
        results["eps"],
        results[f"CMI_{TARGET_IDX}"],
        label=r"$I(X_3; Y \mid X_{-3})$",
        color="#d62728",
        linestyle="--",
        linewidth=2.5,
    )

    ax.set_title("Comparison of Mutual Information Terms")
    ax.set_xlabel(r"Error Probability $\epsilon$")
    ax.set_ylabel("Bits")
    ax.set_xlim(0.0, EPSILON_MAX)
    ax.legend(frameon=False, loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.3)
    save_figure(fig, MI_FIG_STEM)


def main() -> None:
    print("Computing analytical Hamming (7,4) terms...")
    results = compute_epsilon_sweep()
    configure_plot_style()
    print("Plotting paper panels...")
    plot_redundancy_vulnerability(results)
    plot_mutual_information_terms(results)


if __name__ == "__main__":
    main()
