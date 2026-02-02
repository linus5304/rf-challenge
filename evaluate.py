"""
Evaluation script for RF Signal Separation Models

Evaluates trained models on validation data and compares against LMMSE baseline.
Computes MSE for separation task and BER for demodulation task.

Usage:
    python3.10 evaluate.py --model checkpoints/unet_small_best.keras
    python3.10 evaluate.py --model checkpoints/unet_best.keras --plot
    python3.10 evaluate.py --model checkpoints/wavenet_best.keras --compare_lmmse
"""

import os
import sys
import argparse
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rfcutils

# Try to import tensorflow
try:
    import tensorflow as tf
except ImportError:
    tf = None

# Constants
WINDOW_LEN = 40960
SINR_RANGE = np.arange(-12, 4.5, 1.5)
INTERFERENCE_TYPES = ['EMISignal1', 'CommSignal2', 'CommSignal3']
OVERSAMPLE_FACTOR = 16


def complex_to_channels(sig):
    """Convert complex signal to 2-channel real representation."""
    return np.stack([sig.real, sig.imag], axis=-1).astype(np.float32)


def channels_to_complex(channels):
    """Convert 2-channel real representation back to complex."""
    return channels[..., 0] + 1j * channels[..., 1]


def evaluate_separation_mse(model, sig_type, sinr_db, n_samples=50):
    """
    Evaluate separation MSE at a specific SINR level.

    Returns:
        mse: Mean squared error
        mse_std: Standard deviation of MSE
    """
    mses = []

    for _ in range(n_samples):
        # Generate mixture
        sig_mixture, sig_soi, sig_interference = rfcutils.create_sep_mixture(
            sig_type, sinr_db, dataset_type="val"
        )

        # Prepare input
        X = complex_to_channels(sig_mixture)[np.newaxis, ...]

        # Predict
        y_pred = model.predict(X, verbose=0)
        y_pred_complex = channels_to_complex(y_pred[0])

        # Compute MSE
        mse = np.mean(np.abs(y_pred_complex - sig_soi) ** 2)
        mses.append(mse)

    return np.mean(mses), np.std(mses)


def evaluate_demodulation_ber(model, sig_type, sinr_db, n_samples=50):
    """
    Evaluate demodulation BER at a specific SINR level.

    Uses matched filter demodulation on the separated signal.

    Returns:
        ber: Bit error rate
        ber_std: Standard deviation of BER
    """
    bers = []

    for _ in range(n_samples):
        # Generate mixture with known bits
        sig_mixture, sig_soi, sig_interference, msg_bits = rfcutils.create_demod_mixture(
            sig_type, sinr_db, dataset_type="val"
        )

        # Prepare input
        X = complex_to_channels(sig_mixture)[np.newaxis, ...]

        # Predict
        y_pred = model.predict(X, verbose=0)
        y_pred_complex = channels_to_complex(y_pred[0])

        # Demodulate
        bit_est = rfcutils.matched_filter_demod(y_pred_complex)

        # Compute BER
        ber = rfcutils.eval_ber(bit_est, msg_bits)
        bers.append(ber)

    return np.mean(bers), np.std(bers)


def evaluate_baseline_mse(sig_type, sinr_db, n_samples=50):
    """
    Evaluate MSE when using the mixture directly (no separation).
    This serves as a baseline for comparison.
    """
    mses = []

    for _ in range(n_samples):
        sig_mixture, sig_soi, sig_interference = rfcutils.create_sep_mixture(
            sig_type, sinr_db, dataset_type="val"
        )

        # Use mixture as estimate (no processing)
        mse = np.mean(np.abs(sig_mixture - sig_soi) ** 2)
        mses.append(mse)

    return np.mean(mses), np.std(mses)


def evaluate_baseline_ber(sig_type, sinr_db, n_samples=50):
    """
    Evaluate BER when demodulating the mixture directly (no separation).
    """
    bers = []

    for _ in range(n_samples):
        sig_mixture, sig_soi, sig_interference, msg_bits = rfcutils.create_demod_mixture(
            sig_type, sinr_db, dataset_type="val"
        )

        # Demodulate mixture directly
        bit_est = rfcutils.matched_filter_demod(sig_mixture)

        # Compute BER
        ber = rfcutils.eval_ber(bit_est, msg_bits)
        bers.append(ber)

    return np.mean(bers), np.std(bers)


def run_full_evaluation(model, interference_types=None, sinr_range=None,
                        n_samples=50, include_baseline=True):
    """
    Run full evaluation across all SINR levels and interference types.

    Returns:
        results: Dictionary with MSE and BER results
    """
    if interference_types is None:
        interference_types = INTERFERENCE_TYPES
    if sinr_range is None:
        sinr_range = SINR_RANGE

    results = {
        'sinr_range': sinr_range,
        'interference_types': interference_types,
        'separation': {},
        'demodulation': {},
    }

    for sig_type in interference_types:
        print(f"\nEvaluating {sig_type}...")
        results['separation'][sig_type] = {'mse': [], 'mse_std': []}
        results['demodulation'][sig_type] = {'ber': [], 'ber_std': []}

        if include_baseline:
            results['separation'][sig_type]['baseline_mse'] = []
            results['demodulation'][sig_type]['baseline_ber'] = []

        for sinr_db in tqdm(sinr_range, desc=f"SINR levels"):
            # Model evaluation
            mse, mse_std = evaluate_separation_mse(model, sig_type, sinr_db, n_samples)
            ber, ber_std = evaluate_demodulation_ber(model, sig_type, sinr_db, n_samples)

            results['separation'][sig_type]['mse'].append(mse)
            results['separation'][sig_type]['mse_std'].append(mse_std)
            results['demodulation'][sig_type]['ber'].append(ber)
            results['demodulation'][sig_type]['ber_std'].append(ber_std)

            if include_baseline:
                baseline_mse, _ = evaluate_baseline_mse(sig_type, sinr_db, n_samples)
                baseline_ber, _ = evaluate_baseline_ber(sig_type, sinr_db, n_samples)
                results['separation'][sig_type]['baseline_mse'].append(baseline_mse)
                results['demodulation'][sig_type]['baseline_ber'].append(baseline_ber)

    return results


def plot_results(results, output_dir='plots'):
    """Generate plots from evaluation results."""
    os.makedirs(output_dir, exist_ok=True)

    sinr_range = results['sinr_range']
    interference_types = results['interference_types']

    # Plot MSE vs SINR for each interference type
    fig, axes = plt.subplots(1, len(interference_types), figsize=(5 * len(interference_types), 4))
    if len(interference_types) == 1:
        axes = [axes]

    for ax, sig_type in zip(axes, interference_types):
        mse = results['separation'][sig_type]['mse']
        mse_std = results['separation'][sig_type]['mse_std']

        ax.errorbar(sinr_range, mse, yerr=mse_std, marker='o', label='Model', capsize=3)

        if 'baseline_mse' in results['separation'][sig_type]:
            baseline = results['separation'][sig_type]['baseline_mse']
            ax.plot(sinr_range, baseline, 'r--', marker='x', label='No separation')

        ax.set_xlabel('SINR (dB)')
        ax.set_ylabel('MSE')
        ax.set_title(f'Separation MSE: {sig_type}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_yscale('log')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'separation_mse.png'), dpi=150)
    plt.close()

    # Plot BER vs SINR
    fig, axes = plt.subplots(1, len(interference_types), figsize=(5 * len(interference_types), 4))
    if len(interference_types) == 1:
        axes = [axes]

    for ax, sig_type in zip(axes, interference_types):
        ber = results['demodulation'][sig_type]['ber']
        ber_std = results['demodulation'][sig_type]['ber_std']

        ax.errorbar(sinr_range, ber, yerr=ber_std, marker='o', label='Model', capsize=3)

        if 'baseline_ber' in results['demodulation'][sig_type]:
            baseline = results['demodulation'][sig_type]['baseline_ber']
            ax.plot(sinr_range, baseline, 'r--', marker='x', label='No separation')

        ax.set_xlabel('SINR (dB)')
        ax.set_ylabel('BER')
        ax.set_title(f'Demodulation BER: {sig_type}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_yscale('log')
        ax.set_ylim([1e-4, 0.6])

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'demodulation_ber.png'), dpi=150)
    plt.close()

    print(f"Plots saved to {output_dir}/")


def print_results_table(results):
    """Print results as a formatted table."""
    sinr_range = results['sinr_range']
    interference_types = results['interference_types']

    print("\n" + "=" * 80)
    print("SEPARATION MSE RESULTS")
    print("=" * 80)

    # Header
    header = f"{'SINR (dB)':<12}"
    for sig_type in interference_types:
        header += f"{sig_type:<20}"
    print(header)
    print("-" * 80)

    # Data rows
    for i, sinr in enumerate(sinr_range):
        row = f"{sinr:<12.1f}"
        for sig_type in interference_types:
            mse = results['separation'][sig_type]['mse'][i]
            row += f"{mse:<20.6f}"
        print(row)

    print("\n" + "=" * 80)
    print("DEMODULATION BER RESULTS")
    print("=" * 80)

    # Header
    print(header)
    print("-" * 80)

    # Data rows
    for i, sinr in enumerate(sinr_range):
        row = f"{sinr:<12.1f}"
        for sig_type in interference_types:
            ber = results['demodulation'][sig_type]['ber'][i]
            row += f"{ber:<20.4f}"
        print(row)


def visualize_separation(model, sig_type='EMISignal1', sinr_db=0, output_dir='plots'):
    """Visualize a single separation example."""
    os.makedirs(output_dir, exist_ok=True)

    # Generate sample
    sig_mixture, sig_soi, sig_interference = rfcutils.create_sep_mixture(
        sig_type, sinr_db, dataset_type="val"
    )

    # Predict
    X = complex_to_channels(sig_mixture)[np.newaxis, ...]
    y_pred = model.predict(X, verbose=0)
    y_pred_complex = channels_to_complex(y_pred[0])

    # Compute metrics
    mse = np.mean(np.abs(y_pred_complex - sig_soi) ** 2)

    # Plot
    fig, axes = plt.subplots(4, 1, figsize=(12, 10))

    # Time indices for zoom
    t_start, t_end = 10000, 12000

    # Mixture
    axes[0].plot(np.real(sig_mixture[t_start:t_end]), 'b', alpha=0.7)
    axes[0].set_title('Input Mixture (Real Part)')
    axes[0].set_ylabel('Amplitude')

    # True SOI
    axes[1].plot(np.real(sig_soi[t_start:t_end]), 'g', alpha=0.7)
    axes[1].set_title('True SOI (Real Part)')
    axes[1].set_ylabel('Amplitude')

    # Predicted SOI
    axes[2].plot(np.real(y_pred_complex[t_start:t_end]), 'r', alpha=0.7)
    axes[2].set_title(f'Predicted SOI (Real Part) - MSE: {mse:.6f}')
    axes[2].set_ylabel('Amplitude')

    # Overlay comparison
    axes[3].plot(np.real(sig_soi[t_start:t_end]), 'g', alpha=0.5, label='True')
    axes[3].plot(np.real(y_pred_complex[t_start:t_end]), 'r', alpha=0.5, label='Predicted')
    axes[3].set_title('Comparison')
    axes[3].set_ylabel('Amplitude')
    axes[3].set_xlabel('Sample')
    axes[3].legend()

    plt.suptitle(f'{sig_type} at SINR={sinr_db}dB')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'separation_example_{sig_type}_{sinr_db}dB.png'), dpi=150)
    plt.close()

    print(f"Visualization saved to {output_dir}/separation_example_{sig_type}_{sinr_db}dB.png")


def main():
    parser = argparse.ArgumentParser(description='Evaluate RF Signal Separation Model')

    parser.add_argument('--model', type=str, required=True,
                        help='Path to trained model (.keras file)')
    parser.add_argument('--interference', type=str, default=None,
                        help='Comma-separated interference types (default: all)')
    parser.add_argument('--n_samples', type=int, default=50,
                        help='Number of samples per SINR level')
    parser.add_argument('--plot', action='store_true',
                        help='Generate plots')
    parser.add_argument('--visualize', action='store_true',
                        help='Generate separation visualization')
    parser.add_argument('--output_dir', type=str, default='plots',
                        help='Output directory for plots')
    parser.add_argument('--no_baseline', action='store_true',
                        help='Skip baseline comparison')

    args = parser.parse_args()

    if tf is None:
        print("Error: TensorFlow not installed. Cannot load model.")
        sys.exit(1)

    # Load model
    print(f"Loading model from {args.model}...")
    model = tf.keras.models.load_model(args.model)

    # Parse interference types
    interference_types = args.interference.split(',') if args.interference else None

    # Run evaluation
    print("\nRunning evaluation...")
    results = run_full_evaluation(
        model,
        interference_types=interference_types,
        n_samples=args.n_samples,
        include_baseline=not args.no_baseline
    )

    # Print results
    print_results_table(results)

    # Generate plots
    if args.plot:
        plot_results(results, args.output_dir)

    # Generate visualization
    if args.visualize:
        sig_type = interference_types[0] if interference_types else 'EMISignal1'
        for sinr_db in [-6, 0, 3]:
            visualize_separation(model, sig_type, sinr_db, args.output_dir)


if __name__ == '__main__':
    main()
