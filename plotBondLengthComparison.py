import json
import matplotlib.pyplot as plt


def _load_bond_length_data(input_file):
    """Load and sort bond-length comparison records by R."""
    with open(input_file, "r") as f:
        data = json.load(f)

    results = sorted(data["results"], key=lambda r: r["R"])
    return data["N"], data["M"], data["alpha"], results


def plotBondLengthEnergies(input_file="bondLengthComparison.json", output_file="bondLengthEnergies.png"):
    """Plot total ground-state energies (FCI, SDP, Projection, ADMM) vs. bond length R (Å)."""
    N, M, alpha, results = _load_bond_length_data(input_file)

    R_vals = [res["R"] for res in results]
    E_fci = [res["E_FCI"] for res in results]
    E_sdp = [res["E_SDP"] for res in results]
    E_proj = [res["E_proj"] for res in results]
    E_admm = [res["E_ADMM"] for res in results]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(R_vals, E_fci, linestyle="-", color="black", marker="o", label="FCI")
    ax.plot(R_vals, E_sdp, linestyle="--", color="tab:blue", marker="x", label="SDP")
    ax.plot(R_vals, E_proj, linestyle="-.", color="tab:green", marker="s", label="Projection")
    ax.plot(R_vals, E_admm, linestyle=":", color="tab:red", marker="^", label="ADMM")

    ax.set_xlabel("Bond length $R$ (Å)", fontsize=14)
    ax.set_ylabel("Total Energy ($E_h$)", fontsize=14)
    ax.set_title(f"H$_6$ Total Energy vs. Bond Length ($N={N}, M={M}, \\alpha={alpha}$)", fontsize=15)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=12)

    plt.tight_layout()
    plt.savefig(output_file)
    plt.close(fig)


def plotBondLengthEnergyDiff(input_file="bondLengthComparison.json", output_file="bondLengthEnergyDiff.png"):
    """Plot energy difference (E_method - E_FCI) vs. bond length R (Å)."""
    N, M, alpha, results = _load_bond_length_data(input_file)

    R_vals = [res["R"] for res in results]
    diff_sdp = [res["E_SDP"] - res["E_FCI"] for res in results]
    diff_proj = [res["E_proj"] - res["E_FCI"] for res in results]
    diff_admm = [res["E_ADMM"] - res["E_FCI"] for res in results]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axhline(0.0, color="black", linewidth=1.0, linestyle="-", label="FCI reference")
    ax.plot(R_vals, diff_sdp, linestyle="--", color="tab:blue", marker="x", label="SDP - FCI")
    ax.plot(R_vals, diff_proj, linestyle="-.", color="tab:green", marker="s", label="Projection - FCI")
    ax.plot(R_vals, diff_admm, linestyle=":", color="tab:red", marker="^", label="ADMM - FCI")

    ax.set_xlabel("Bond length $R$ (Å)", fontsize=14)
    ax.set_ylabel("$E_{\\mathrm{method}} - E_{\\mathrm{FCI}}$ ($E_h$)", fontsize=14)
    ax.set_title(f"H$_6$ Energy Difference vs. FCI ($N={N}, M={M}, \\alpha={alpha}$)", fontsize=15)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=12)

    plt.tight_layout()
    plt.savefig(output_file)
    plt.close(fig)


if __name__ == "__main__":
    plotBondLengthEnergies()
    plotBondLengthEnergyDiff()
