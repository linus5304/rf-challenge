"""
Training script for RF Signal Separation

Trains U-Net or WaveNet models to separate Signal of Interest (SOI) from interference.
Generates training data on-the-fly using create_sep_mixture().

Usage:
    python3.10 train.py --model unet --epochs 50
    python3.10 train.py --model unet_small --interference EMISignal1
    python3.10 train.py --model wavenet --curriculum
"""

import os
import sys
import argparse
import numpy as np
from tqdm import tqdm
import tensorflow as tf

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rfcutils
from models.unet1d import build_unet1d, build_unet1d_small, compile_model

# Constants
WINDOW_LEN = 40960
SINR_RANGE = np.arange(-12, 4.5, 1.5)  # dB: -12 to +3
INTERFERENCE_TYPES = ['EMISignal1', 'CommSignal2', 'CommSignal3']


def complex_to_channels(sig):
    """Convert complex signal to 2-channel real representation."""
    return np.stack([sig.real, sig.imag], axis=-1).astype(np.float32)


def channels_to_complex(channels):
    """Convert 2-channel real representation back to complex."""
    return channels[..., 0] + 1j * channels[..., 1]


def generate_batch(batch_size, interference_types=None, sinr_range=None, dataset_type="train"):
    """
    Generate a batch of training data on-the-fly.

    Args:
        batch_size: Number of samples per batch
        interference_types: List of interference types to use (default: all)
        sinr_range: Array of SINR values in dB (default: -12 to +3)
        dataset_type: 'train' or 'val'

    Returns:
        X: Input mixtures (batch_size, WINDOW_LEN, 2)
        y: Target SOI signals (batch_size, WINDOW_LEN, 2)
    """
    if interference_types is None:
        interference_types = INTERFERENCE_TYPES
    if sinr_range is None:
        sinr_range = SINR_RANGE

    X = np.zeros((batch_size, WINDOW_LEN, 2), dtype=np.float32)
    y = np.zeros((batch_size, WINDOW_LEN, 2), dtype=np.float32)

    for i in range(batch_size):
        # Random interference type and SINR
        sig_type = np.random.choice(interference_types)
        target_sinr = np.random.choice(sinr_range)

        # Generate mixture
        sig_mixture, sig_soi, sig_interference = rfcutils.create_sep_mixture(
            sig_type, target_sinr, dataset_type=dataset_type
        )

        X[i] = complex_to_channels(sig_mixture)
        y[i] = complex_to_channels(sig_soi)

    return X, y


class DataGenerator(tf.keras.utils.Sequence):
    """Keras data generator for on-the-fly training data generation."""

    def __init__(self, steps_per_epoch, batch_size, interference_types=None,
                 sinr_range=None, dataset_type="train"):
        self.steps_per_epoch = steps_per_epoch
        self.batch_size = batch_size
        self.interference_types = interference_types or INTERFERENCE_TYPES
        self.sinr_range = sinr_range if sinr_range is not None else SINR_RANGE
        self.dataset_type = dataset_type

    def __len__(self):
        return self.steps_per_epoch

    def __getitem__(self, idx):
        return generate_batch(
            self.batch_size,
            self.interference_types,
            self.sinr_range,
            self.dataset_type
        )


def compute_mse(model, n_samples=100, interference_types=None, sinr_range=None):
    """Compute MSE on validation samples."""
    if interference_types is None:
        interference_types = INTERFERENCE_TYPES
    if sinr_range is None:
        sinr_range = SINR_RANGE

    mses = []
    for _ in range(n_samples):
        X, y = generate_batch(1, interference_types, sinr_range, dataset_type="val")
        y_pred = model.predict(X, verbose=0)
        mse = np.mean((y_pred - y) ** 2)
        mses.append(mse)

    return np.mean(mses), np.std(mses)


def train_model(model, args):
    """Main training loop."""

    # Create checkpoint directory
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # Callbacks
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            os.path.join(args.checkpoint_dir, f'{args.model}_best.keras'),
            save_best_only=True,
            monitor='val_loss',
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=args.patience,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=args.patience // 2,
            min_lr=1e-6,
            verbose=1
        ),
        tf.keras.callbacks.TensorBoard(
            log_dir=os.path.join('logs', args.model),
            histogram_freq=0
        )
    ]

    # Parse interference types
    interference_types = args.interference.split(',') if args.interference else INTERFERENCE_TYPES

    # Data generators
    train_gen = DataGenerator(
        steps_per_epoch=args.steps_per_epoch,
        batch_size=args.batch_size,
        interference_types=interference_types,
        dataset_type="train"
    )

    val_gen = DataGenerator(
        steps_per_epoch=args.val_steps,
        batch_size=args.batch_size,
        interference_types=interference_types,
        dataset_type="val"
    )

    # Curriculum learning: start with higher SINR, gradually include lower
    if args.curriculum:
        print("Using curriculum learning...")
        curriculum_stages = [
            np.arange(0, 4.5, 1.5),      # Easy: 0 to +3 dB
            np.arange(-6, 4.5, 1.5),     # Medium: -6 to +3 dB
            np.arange(-12, 4.5, 1.5),    # Hard: -12 to +3 dB (full range)
        ]
        epochs_per_stage = args.epochs // len(curriculum_stages)

        for stage_idx, sinr_range in enumerate(curriculum_stages):
            print(f"\n{'='*50}")
            print(f"Curriculum Stage {stage_idx + 1}/{len(curriculum_stages)}")
            print(f"SINR range: {sinr_range.min():.1f} to {sinr_range.max():.1f} dB")
            print(f"{'='*50}\n")

            train_gen.sinr_range = sinr_range
            val_gen.sinr_range = sinr_range

            model.fit(
                train_gen,
                validation_data=val_gen,
                epochs=epochs_per_stage,
                callbacks=callbacks,
                verbose=1
            )
    else:
        # Standard training
        model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=args.epochs,
            callbacks=callbacks,
            verbose=1
        )

    # Save final model
    final_path = os.path.join(args.checkpoint_dir, f'{args.model}_final.keras')
    model.save(final_path)
    print(f"Final model saved to {final_path}")

    # Evaluate
    print("\n" + "="*50)
    print("Final Evaluation")
    print("="*50)
    mean_mse, std_mse = compute_mse(model, n_samples=100)
    print(f"Validation MSE: {mean_mse:.6f} +/- {std_mse:.6f}")

    return model


def get_model(model_name, learning_rate):
    """Load model by name."""
    if model_name == 'unet':
        model = build_unet1d()
    elif model_name == 'unet_small':
        model = build_unet1d_small()
    elif model_name == 'wavenet':
        try:
            from models.wavenet import build_wavenet
            model = build_wavenet()
        except ImportError:
            raise ValueError("WaveNet model not found. Create models/wavenet.py first.")
    else:
        raise ValueError(f"Unknown model: {model_name}")

    model = compile_model(model, learning_rate=learning_rate)
    return model


def main():
    parser = argparse.ArgumentParser(description='Train RF Signal Separation Model')

    # Model arguments
    parser.add_argument('--model', type=str, default='unet_small',
                        choices=['unet', 'unet_small', 'wavenet'],
                        help='Model architecture')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate')

    # Training arguments
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size')
    parser.add_argument('--steps_per_epoch', type=int, default=100,
                        help='Training steps per epoch')
    parser.add_argument('--val_steps', type=int, default=20,
                        help='Validation steps per epoch')
    parser.add_argument('--patience', type=int, default=10,
                        help='Early stopping patience')

    # Data arguments
    parser.add_argument('--interference', type=str, default=None,
                        help='Comma-separated interference types (default: all)')
    parser.add_argument('--curriculum', action='store_true',
                        help='Use curriculum learning (easy to hard SINR)')

    # Output arguments
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints',
                        help='Directory for model checkpoints')

    # Resume training
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')

    args = parser.parse_args()

    print("="*50)
    print("RF Signal Separation Training")
    print("="*50)
    print(f"Model: {args.model}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Curriculum learning: {args.curriculum}")
    print(f"Interference types: {args.interference or 'all'}")
    print("="*50 + "\n")

    # Build or load model
    if args.resume:
        print(f"Resuming from {args.resume}")
        model = tf.keras.models.load_model(args.resume)
    else:
        model = get_model(args.model, args.lr)
        model.summary()

    # Train
    train_model(model, args)


if __name__ == '__main__':
    main()
