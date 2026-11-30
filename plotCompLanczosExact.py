import json
import matplotlib.pyplot as plt


def _load_comparison_data(input_file):
    """Load and sort Lanczos vs. exact comparison records by matrix dimension D."""
    with open(input_file, 'r') as f:
        data = json.load(f)

    entries = sorted(
        ((int(key.split('_')[1]), val) for key, val in data.items()),
        key=lambda item: item[0],
    )
    D_vals = [d for d, _ in entries]
    records = [val for _, val in entries]
    return D_vals, records


def plotEigenvals(input_file="comparisonLanczosExact.json", output_file="lanczosExactEigenvals.png"):
    """Plot the lowest exact and Lanczos eigenvalues across matrix dimensions D."""
    D_vals, records = _load_comparison_data(input_file)
    eigenvals_exact = [rec["exact_eigenvalues"][0] for rec in records]
    eigenvals_lanczos = [rec["lanczos_eigenvalues"][0] for rec in records]
    delta_eigenvals = [abs(e - l) for e, l in zip(eigenvals_exact, eigenvals_lanczos)]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(D_vals, eigenvals_exact, linestyle='-', color='black', label='Exact')
    ax.plot(D_vals, eigenvals_lanczos, linestyle='--', color='tab:red', label='Lanczos')
    ax.plot(D_vals, delta_eigenvals, linestyle=':', color='tab:blue', label='|Exact - Lanczos|')

    ax.set_xlabel('D', fontsize=14)
    ax.set_ylabel('Lowest Eigenvalue', fontsize=14)
    ax.set_title('Exact vs Lanczos Lowest Eigenvalue', fontsize=16)
    ax.legend(fontsize=12)

    plt.tight_layout()
    plt.savefig(output_file)
    plt.close(fig)


def plotCompTime(input_file="comparisonLanczosExact.json", output_file="lanczosExactCompTime.png"):
    """Plot exact diagonalization and Lanczos computation times across dimensions D."""
    D_vals, records = _load_comparison_data(input_file)
    time_exact = [rec["elapsed_time_exact"] for rec in records]
    time_lanczos = [rec["elapsed_time_lanczos"] for rec in records]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(D_vals, time_exact, linestyle='-', color='black', label='Exact')
    ax.plot(D_vals, time_lanczos, linestyle='--', color='tab:red', label='Lanczos')
    ax.set_yscale('log')

    ax.set_xlabel('D', fontsize=14)
    ax.set_ylabel('Duration (s)', fontsize=14)
    ax.set_title('Computation Time: Exact vs Lanczos', fontsize=16)
    ax.legend(fontsize=12)

    plt.tight_layout()
    plt.savefig(output_file)
    plt.close(fig)



plotEigenvals()
plotCompTime()
