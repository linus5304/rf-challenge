"""
1D U-Net for RF Signal Separation

Architecture designed for:
- Input: Complex RF mixture signal (40960 samples x 2 channels: real/imag)
- Output: Estimated Signal of Interest (SOI) same shape
- Task: Separate SOI from interference in mixed RF signals

Key concepts:
- U-Net uses encoder-decoder with skip connections
- Encoder: Progressively downsamples, capturing context
- Decoder: Upsamples and combines with skip features for precise localization
- 1D version uses Conv1D instead of Conv2D for time-series data
"""

import tensorflow as tf
from tensorflow.keras import layers, Model


def conv_block(x, filters, kernel_size=7, name_prefix=""):
    """Double convolution block with batch norm and ReLU"""
    x = layers.Conv1D(filters, kernel_size, padding='same', name=f"{name_prefix}_conv1")(x)
    x = layers.BatchNormalization(name=f"{name_prefix}_bn1")(x)
    x = layers.ReLU(name=f"{name_prefix}_relu1")(x)

    x = layers.Conv1D(filters, kernel_size, padding='same', name=f"{name_prefix}_conv2")(x)
    x = layers.BatchNormalization(name=f"{name_prefix}_bn2")(x)
    x = layers.ReLU(name=f"{name_prefix}_relu2")(x)
    return x


def encoder_block(x, filters, name_prefix=""):
    """Encoder block: conv block + maxpool for downsampling"""
    skip = conv_block(x, filters, name_prefix=f"{name_prefix}_conv")
    pooled = layers.MaxPooling1D(pool_size=2, name=f"{name_prefix}_pool")(skip)
    return skip, pooled


def decoder_block(x, skip, filters, name_prefix=""):
    """Decoder block: upsample + concatenate skip + conv block"""
    x = layers.UpSampling1D(size=2, name=f"{name_prefix}_upsample")(x)
    x = layers.Concatenate(name=f"{name_prefix}_concat")([x, skip])
    x = conv_block(x, filters, name_prefix=f"{name_prefix}_conv")
    return x


def build_unet1d(input_length=40960, n_channels=2, base_filters=32):
    """
    Build 1D U-Net model for RF signal separation

    Args:
        input_length: Number of samples (default 40960)
        n_channels: Number of input channels (default 2 for real/imag)
        base_filters: Base number of filters (doubles at each level)

    Returns:
        Keras Model with input shape (batch, input_length, n_channels)
        and output shape (batch, input_length, n_channels)

    Architecture:
        Input (40960, 2)
        ├── Encoder 1: 32 filters -> (20480, 32)
        ├── Encoder 2: 64 filters -> (10240, 64)
        ├── Encoder 3: 128 filters -> (5120, 128)
        ├── Encoder 4: 256 filters -> (2560, 256)
        ├── Bottleneck: 512 filters (1280, 512)
        ├── Decoder 4: 256 filters -> (2560, 256)
        ├── Decoder 3: 128 filters -> (5120, 128)
        ├── Decoder 2: 64 filters -> (10240, 64)
        ├── Decoder 1: 32 filters -> (20480, 32)
        └── Output (40960, 2)
    """
    inputs = layers.Input(shape=(input_length, n_channels), name="input")

    # Encoder path (downsample)
    skip1, x = encoder_block(inputs, base_filters, name_prefix="enc1")      # -> 20480
    skip2, x = encoder_block(x, base_filters * 2, name_prefix="enc2")       # -> 10240
    skip3, x = encoder_block(x, base_filters * 4, name_prefix="enc3")       # -> 5120
    skip4, x = encoder_block(x, base_filters * 8, name_prefix="enc4")       # -> 2560

    # Bottleneck
    x = conv_block(x, base_filters * 16, name_prefix="bottleneck")          # 1280, 512

    # Decoder path (upsample with skip connections)
    x = decoder_block(x, skip4, base_filters * 8, name_prefix="dec4")       # -> 2560
    x = decoder_block(x, skip3, base_filters * 4, name_prefix="dec3")       # -> 5120
    x = decoder_block(x, skip2, base_filters * 2, name_prefix="dec2")       # -> 10240
    x = decoder_block(x, skip1, base_filters, name_prefix="dec1")           # -> 20480

    # Final upsample to match input size
    x = layers.UpSampling1D(size=2, name="final_upsample")(x)               # -> 40960

    # Output layer - linear activation for regression
    outputs = layers.Conv1D(n_channels, kernel_size=1, padding='same',
                           activation='linear', name="output")(x)

    model = Model(inputs, outputs, name="UNet1D_RF_Separator")
    return model


def build_unet1d_small(input_length=40960, n_channels=2, base_filters=16):
    """
    Smaller U-Net variant for faster training/experimentation
    Uses fewer filters and 3 encoder levels instead of 4
    """
    inputs = layers.Input(shape=(input_length, n_channels), name="input")

    # Encoder (3 levels)
    skip1, x = encoder_block(inputs, base_filters, name_prefix="enc1")
    skip2, x = encoder_block(x, base_filters * 2, name_prefix="enc2")
    skip3, x = encoder_block(x, base_filters * 4, name_prefix="enc3")

    # Bottleneck
    x = conv_block(x, base_filters * 8, name_prefix="bottleneck")

    # Decoder
    x = decoder_block(x, skip3, base_filters * 4, name_prefix="dec3")
    x = decoder_block(x, skip2, base_filters * 2, name_prefix="dec2")
    x = decoder_block(x, skip1, base_filters, name_prefix="dec1")

    # Final upsample
    x = layers.UpSampling1D(size=2, name="final_upsample")(x)

    outputs = layers.Conv1D(n_channels, kernel_size=1, padding='same',
                           activation='linear', name="output")(x)

    model = Model(inputs, outputs, name="UNet1D_Small")
    return model


def compile_model(model, learning_rate=1e-3):
    """
    Compile model with MSE loss for signal separation

    MSE measures waveform accuracy: lower is better.
    Mean Squared Error between estimated and true SOI.
    """
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='mse',
        metrics=['mae']  # Mean Absolute Error as additional metric
    )
    return model


if __name__ == "__main__":
    # Test model creation
    print("Building U-Net 1D model...")
    model = build_unet1d()
    model.summary()

    print("\n" + "="*50)
    print("Building small U-Net 1D model...")
    model_small = build_unet1d_small()
    model_small.summary()

    # Test forward pass
    import numpy as np
    test_input = np.random.randn(2, 40960, 2).astype(np.float32)
    print(f"\nTest input shape: {test_input.shape}")

    output = model(test_input)
    print(f"Output shape: {output.shape}")

    output_small = model_small(test_input)
    print(f"Small model output shape: {output_small.shape}")
