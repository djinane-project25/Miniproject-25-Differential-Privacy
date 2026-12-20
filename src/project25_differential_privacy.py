"""
Project 25: Experimental Study of Differential Privacy Through Noise Addition
Medical scenario using synthetic patient data.

IMPORTANT:
- This is an educational demonstration, not a clinical system.
- The dataset is synthetic; it contains no real patient records.
- The formal guarantee described here applies to one release of the bounded
  mean glucose query under fixed-size replace-one adjacency, using the Laplace
  mechanism with correctly calibrated sensitivity.
- Releasing multiple statistics or repeated queries requires privacy-budget
  accounting (composition), which is not implemented as a production system.

Install:
    pip install numpy pandas matplotlib

Run:
    python project25_differential_privacy.py

Outputs are created in an "outputs" folder next to this script.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# Configuration
# -----------------------------
RANDOM_SEED = 20261208
N_PATIENTS = 1000
N_REPETITIONS = 500

GLUCOSE_MIN = 60.0
GLUCOSE_MAX = 250.0

EPSILON_VALUES = [0.1, 0.5, 1.0, 2.0, 5.0]

OUTPUT_DIR = Path("outputs")
GRAPHS_DIR = OUTPUT_DIR / "graphs"


# -----------------------------
# Part 1: Generate synthetic data
# -----------------------------
def generate_synthetic_data(n_patients=N_PATIENTS, seed=RANDOM_SEED):
    """Generate a reproducible, entirely synthetic medical-style dataset."""
    rng = np.random.default_rng(seed)

    age = np.clip(
        rng.normal(loc=42, scale=15, size=n_patients), 18, 90
    ).round().astype(int)

    glucose = np.clip(
        rng.normal(loc=108 + 0.22 * (age - 42), scale=24, size=n_patients),
        GLUCOSE_MIN,
        GLUCOSE_MAX,
    ).round(1)

    blood_pressure = np.clip(
        rng.normal(loc=112 + 0.42 * (age - 42), scale=14, size=n_patients),
        80,
        200,
    ).round(1)

    cholesterol = np.clip(
        rng.normal(loc=185 + 0.35 * (age - 42), scale=32, size=n_patients),
        100,
        350,
    ).round(1)

    return pd.DataFrame({
        "Patient_ID": [f"P{i:04d}" for i in range(1, n_patients + 1)],
        "Age": age,
        "Blood_Glucose_mg_dL": glucose,
        "Systolic_Blood_Pressure_mmHg": blood_pressure,
        "Cholesterol_mg_dL": cholesterol,
    })


# -----------------------------
# Part 2: Reference statistics
# -----------------------------
def calculate_reference_statistics(data):
    """Calculate descriptive statistics before adding any noise."""
    glucose = data["Blood_Glucose_mg_dL"]
    return {
        "count": int(glucose.count()),
        "mean": float(glucose.mean()),
        "median": float(glucose.median()),
        "std": float(glucose.std(ddof=1)),
        "min": float(glucose.min()),
        "max": float(glucose.max()),
    }


# -----------------------------
# Part 3: Sensitivity
# -----------------------------
def calculate_mean_sensitivity(lower, upper, n_records):
    """
    Global sensitivity of the mean under fixed-size replace-one adjacency.

    Each person's value is bounded to [lower, upper].
    Replacing one record can change the mean by at most (upper-lower)/n.
    """
    if n_records <= 0:
        raise ValueError("n_records must be positive.")
    if lower >= upper:
        raise ValueError("lower must be smaller than upper.")
    return (upper - lower) / n_records


# -----------------------------
# Part 4: Laplace mechanism
# -----------------------------
def add_laplace_noise(value, sensitivity, epsilon, rng):
    """
    Add Laplace noise calibrated to epsilon-DP for this one query.
    Laplace scale b = sensitivity / epsilon.
    """
    if epsilon <= 0:
        raise ValueError("epsilon must be greater than zero.")
    if sensitivity < 0:
        raise ValueError("sensitivity cannot be negative.")

    scale = sensitivity / epsilon
    noise = rng.laplace(loc=0.0, scale=scale)
    return float(value + noise), float(noise), float(scale)


# -----------------------------
# Part 5: Run experiments
# -----------------------------
def run_experiments(reference_mean, sensitivity, epsilon_values,
                    repetitions=N_REPETITIONS, seed=RANDOM_SEED + 1):
    """Repeat the noisy query to estimate utility loss for each epsilon."""
    rng = np.random.default_rng(seed)
    all_runs = []
    summaries = []

    for epsilon in epsilon_values:
        errors = []

        for repetition in range(1, repetitions + 1):
            noisy_before_postprocessing, noise, scale = add_laplace_noise(
                reference_mean, sensitivity, epsilon, rng
            )

            # Post-processing: the mean of bounded values must lie in [L, U].
            # Clipping the released result preserves DP.
            released_result = float(np.clip(
                noisy_before_postprocessing, GLUCOSE_MIN, GLUCOSE_MAX
            ))

            signed_error = released_result - reference_mean
            absolute_error = abs(signed_error)
            errors.append(signed_error)

            all_runs.append({
                "Epsilon": epsilon,
                "Repetition": repetition,
                "Reference_Mean": reference_mean,
                "Noise_Scale_b": scale,
                "Sampled_Noise": noise,
                "Noisy_Mean_Before_Clipping": noisy_before_postprocessing,
                "Released_Noisy_Mean": released_result,
                "Signed_Error": signed_error,
                "Absolute_Error": absolute_error,
            })

        errors = np.asarray(errors)
        summaries.append({
            "Epsilon": epsilon,
            "Laplace_Scale_b": sensitivity / epsilon,
            "Reference_Mean": reference_mean,
            "Mean_Released_Result": float(np.mean(
                [row["Released_Noisy_Mean"] for row in all_runs
                 if row["Epsilon"] == epsilon]
            )),
            "MAE": float(np.mean(np.abs(errors))),
            "RMSE": float(np.sqrt(np.mean(errors ** 2))),
            "Mean_Absolute_Error_Percent_of_Reference":
                float(np.mean(np.abs(errors)) / reference_mean * 100),
            "Empirical_Error_Std": float(np.std(errors, ddof=1)),
        })

    return pd.DataFrame(all_runs), pd.DataFrame(summaries)


# -----------------------------
# Part 6: Visualizations
# -----------------------------
def create_graphs(all_runs, summary, reference_mean):
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8.5, 5.2))
    plt.plot(summary["Epsilon"], summary["MAE"], marker="o")
    plt.xscale("log")
    plt.xlabel("Privacy budget (epsilon, log scale)")
    plt.ylabel("Mean Absolute Error (mg/dL)")
    plt.title("Utility loss vs privacy budget")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "01_epsilon_vs_mae.png", dpi=180)
    plt.close()

    epsilon_values = summary["Epsilon"].tolist()
    error_groups = [
        all_runs.loc[all_runs["Epsilon"] == e, "Signed_Error"].values
        for e in epsilon_values
    ]
    plt.figure(figsize=(8.5, 5.2))
    plt.boxplot(error_groups, tick_labels=[str(e) for e in epsilon_values],
                showfliers=False)
    plt.axhline(0, linestyle="--")
    plt.xlabel("Privacy budget (epsilon)")
    plt.ylabel("Released result error (mg/dL)")
    plt.title("Distribution of errors at each epsilon")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "02_error_distributions.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8.5, 5.2))
    plt.plot(summary["Epsilon"], summary["Laplace_Scale_b"], marker="o")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Privacy budget (epsilon, log scale)")
    plt.ylabel("Laplace scale b (mg/dL, log scale)")
    plt.title("Laplace noise scale vs epsilon")
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "03_noise_scale_vs_epsilon.png", dpi=180)
    plt.close()

    plt.figure(figsize=(9, 5.2))
    for epsilon in epsilon_values:
        values = all_runs.loc[
            all_runs["Epsilon"] == epsilon, "Released_Noisy_Mean"
        ].head(25).values
        plt.plot(range(1, len(values) + 1), values, marker=".",
                 linewidth=1, label=f"epsilon={epsilon}")
    plt.axhline(reference_mean, linestyle="--",
                label=f"Reference mean={reference_mean:.2f}")
    plt.xlabel("Experiment number (first 25 repetitions)")
    plt.ylabel("Released mean glucose (mg/dL)")
    plt.title("Noisy mean estimates compared with reference")
    plt.legend(ncol=2)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "04_reference_vs_noisy_estimates.png", dpi=180)
    plt.close()


# -----------------------------
# Part 7: Main program
# -----------------------------
def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

    print("PROJECT 25: DIFFERENTIAL PRIVACY EXPERIMENT")
    print("-" * 55)

    data = generate_synthetic_data()
    data.to_csv(OUTPUT_DIR / "synthetic_medical_data.csv", index=False)

    stats = calculate_reference_statistics(data)
    reference_mean = stats["mean"]

    sensitivity = calculate_mean_sensitivity(
        GLUCOSE_MIN, GLUCOSE_MAX, len(data)
    )

    print(f"Number of synthetic patients: {stats['count']}")
    print(f"Reference mean glucose: {reference_mean:.4f} mg/dL")
    print(f"Glucose bounds: [{GLUCOSE_MIN}, {GLUCOSE_MAX}]")
    print(f"Mean sensitivity: {sensitivity:.6f}")

    all_runs, summary = run_experiments(
        reference_mean, sensitivity, EPSILON_VALUES, N_REPETITIONS
    )

    pd.DataFrame(
        [{"Statistic": key, "Value": value} for key, value in stats.items()]
    ).to_csv(OUTPUT_DIR / "reference_statistics.csv", index=False)

    all_runs.to_csv(OUTPUT_DIR / "all_experiment_runs.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "comparative_results.csv", index=False)

    create_graphs(all_runs, summary, reference_mean)

    print("\\nCOMPARATIVE RESULTS")
    print(summary.to_string(index=False))
    print(f"\\nFiles saved in: {OUTPUT_DIR.resolve()}")
    print("Experiment completed successfully.")


if __name__ == "__main__":
    main()
