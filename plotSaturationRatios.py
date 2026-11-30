import json
import matplotlib.pyplot as plt


def plotSaturationRatios(input_file="saturationRatios.json", output_file="saturationRatios.png"):
    """Plot Gamma, Q, and G saturation ratios vs. M for SDP, Projection, and ADMM."""
    with open(input_file, "r") as f:
        data = json.load(f)

    N = data["N"]
    g = data["g"]
    results = data["results"]

    M_vals = [res["M"] for res in results]

    methods = [
        ("SDP", "--", "x", "tab:blue"),
        ("Projection", "-.", "s", "tab:green"),
        ("ADMM", ":", "^", "tab:red"),
    ]
    conditions = [
        ("SaturationRatioGamma", r"$\Gamma$ Saturation Ratio"),
        ("SaturationRatioQ", r"$Q$ Saturation Ratio"),
        ("SaturationRatioG", r"$G$ Saturation Ratio"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)

    for ax, (field, ylabel) in zip(axes, conditions):
        for method, linestyle, marker, color in methods:
            vals = [res[method][field] for res in results]
            ax.plot(M_vals, vals, linestyle=linestyle, marker=marker, color=color, label=method)

        ax.set_xlabel("M", fontsize=12)
        ax.set_title(ylabel, fontsize=13)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=10)

    axes[0].set_ylabel("Saturation Ratio", fontsize=12)
    fig.suptitle(f"Saturation Ratios vs M (N={N}, g={g})", fontsize=15)
    plt.tight_layout()
    plt.savefig(output_file)
    plt.close(fig)


if __name__ == "__main__":
    plotSaturationRatios()
