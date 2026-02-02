"""
WaveNet-inspired architecture for RF Signal Separation

Key features:
- Dilated causal convolutions for large receptive field
- Residual connections for gradient flow
- Skip connections for multi-scale feature aggregation
- Gated activation units (tanh * sigmoid)

Architecture adapted for:
- Input: Complex RF mixture signal (40960 samples x 2 channels: real/imag)
- Output: Estimated Signal of Interest (SOI) same shape
- Task: Separate SOI from interference in mixed RF signals

Reference:
    van den Oord et al., "WaveNet: A Generative Model for Raw Audio", 2016
"""

import tensorflow as tf
from tensorflow.keras import layers, Model


class GatedResidualBlock(layers.Layer):
    """
    Gated residual block with dilated convolution.

    Structure:
        Input -> DilatedConv -> Split -> [Tanh, Sigmoid] -> Multiply
                                                            |
                                                            v
                                                  -> 1x1 Conv (residual)
                                                  -> 1x1 Conv (skip)
    """

    def __init__(self, filters, kernel_size, dilation_rate, name_prefix=""):
        super().__init__(name=f"{name_prefix}_gated_block")
        self.filters = filters
        self.kernel_size = kernel_size
        self.dilation_rate = dilation_rate

        # Dilated convolution (outputs 2x filters for gating)
        self.dilated_conv = layers.Conv1D(
            filters * 2,
            kernel_size,
            dilation_rate=dilation_rate,
            padding='same',
            name=f"{name_prefix}_dilated_conv"
        )

        # 1x1 convolution for residual output
        self.res_conv = layers.Conv1D(
            filters,
            1,
            padding='same',
            name=f"{name_prefix}_res_conv"
        )

        # 1x1 convolution for skip output
        self.skip_conv = layers.Conv1D(
            filters,
            1,
            padding='same',
            name=f"{name_prefix}_skip_conv"
        )

    def call(self, inputs):
        # Dilated convolution
        x = self.dilated_conv(inputs)

        # Split into filter and gate
        filter_out = x[..., :self.filters]
        gate_out = x[..., self.filters:]

        # Gated activation
        gated = tf.nn.tanh(filter_out) * tf.nn.sigmoid(gate_out)

        # Residual and skip outputs
        residual = self.res_conv(gated) + inputs  # Residual connection
        skip = self.skip_conv(gated)

        return residual, skip


def build_wavenet(input_length=40960, n_channels=2, residual_filters=32,
                  skip_filters=64, n_blocks=3, n_layers_per_block=10,
                  kernel_size=3):
    """
    Build WaveNet-style model for RF signal separation.

    Args:
        input_length: Number of samples (default 40960)
        n_channels: Number of input channels (default 2 for real/imag)
        residual_filters: Filters in residual blocks
        skip_filters: Filters in skip connections
        n_blocks: Number of dilation cycles (blocks)
        n_layers_per_block: Layers per block (dilation doubles each layer)
        kernel_size: Convolution kernel size

    Returns:
        Keras Model

    Architecture:
        - Input projection: 2 -> residual_filters
        - Stacked gated residual blocks with exponentially increasing dilation
        - Skip connection aggregation
        - Output projection: skip_filters -> 2

    Receptive field:
        With kernel_size=3, n_blocks=3, n_layers_per_block=10:
        RF = n_blocks * sum(2^i for i in range(n_layers_per_block)) * (kernel_size - 1)
           = 3 * 1023 * 2 = 6138 samples per side

    The dilation pattern resets each block:
        Block 1: 1, 2, 4, 8, 16, 32, 64, 128, 256, 512
        Block 2: 1, 2, 4, 8, 16, 32, 64, 128, 256, 512
        Block 3: 1, 2, 4, 8, 16, 32, 64, 128, 256, 512
    """
    inputs = layers.Input(shape=(input_length, n_channels), name="input")

    # Initial causal convolution to project to residual_filters
    x = layers.Conv1D(
        residual_filters,
        kernel_size,
        padding='same',
        name='input_conv'
    )(inputs)

    # Collect skip connections
    skip_connections = []

    # Stacked dilated blocks
    for block_idx in range(n_blocks):
        for layer_idx in range(n_layers_per_block):
            dilation_rate = 2 ** layer_idx
            name_prefix = f"block{block_idx}_layer{layer_idx}"

            block = GatedResidualBlock(
                residual_filters,
                kernel_size,
                dilation_rate,
                name_prefix
            )

            x, skip = block(x)
            skip_connections.append(skip)

    # Aggregate skip connections
    skip_sum = layers.Add(name='skip_aggregate')(skip_connections)
    skip_sum = layers.ReLU(name='skip_relu')(skip_sum)

    # Output projection
    out = layers.Conv1D(
        skip_filters,
        1,
        padding='same',
        activation='relu',
        name='output_conv1'
    )(skip_sum)

    out = layers.Conv1D(
        n_channels,
        1,
        padding='same',
        activation='linear',
        name='output_conv2'
    )(out)

    model = Model(inputs, out, name="WaveNet_RF_Separator")
    return model


def build_wavenet_small(input_length=40960, n_channels=2):
    """
    Smaller WaveNet variant for faster experimentation.
    Uses fewer blocks and layers.
    """
    return build_wavenet(
        input_length=input_length,
        n_channels=n_channels,
        residual_filters=16,
        skip_filters=32,
        n_blocks=2,
        n_layers_per_block=8,
        kernel_size=3
    )


def build_wavenet_large(input_length=40960, n_channels=2):
    """
    Larger WaveNet variant for maximum performance.
    Uses more filters and layers.
    """
    return build_wavenet(
        input_length=input_length,
        n_channels=n_channels,
        residual_filters=64,
        skip_filters=128,
        n_blocks=4,
        n_layers_per_block=10,
        kernel_size=3
    )


def compile_model(model, learning_rate=1e-3):
    """
    Compile model with MSE loss for signal separation.
    """
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='mse',
        metrics=['mae']
    )
    return model


if __name__ == "__main__":
    import numpy as np

    print("Building WaveNet model...")
    model = build_wavenet()
    model.summary()

    # Calculate receptive field
    n_blocks = 3
    n_layers_per_block = 10
    kernel_size = 3
    rf = n_blocks * sum(2**i for i in range(n_layers_per_block)) * (kernel_size - 1)
    print(f"\nTheoretical receptive field: {rf} samples ({rf/40960*100:.1f}% of input)")

    print("\n" + "="*50)
    print("Building small WaveNet model...")
    model_small = build_wavenet_small()
    model_small.summary()

    # Test forward pass
    test_input = np.random.randn(2, 40960, 2).astype(np.float32)
    print(f"\nTest input shape: {test_input.shape}")

    output = model(test_input)
    print(f"Output shape: {output.shape}")

    output_small = model_small(test_input)
    print(f"Small model output shape: {output_small.shape}")
