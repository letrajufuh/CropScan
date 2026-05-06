"""
macOS / Apple Silicon device configuration.
Call setup() once at process start before any model is built.
"""

import os
import platform
import tensorflow as tf


def setup() -> dict:
    is_apple_silicon = platform.machine() == "arm64"

    # Allow Metal GPU memory to grow on demand instead of pre-allocating all VRAM
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    # Apple Silicon has 8 cores (typically 4P + 4E).
    # inter = parallelism between independent ops (keep low on unified memory)
    # intra = parallelism within a single op (use all cores)
    num_cores = os.cpu_count() or 4
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.threading.set_intra_op_parallelism_threads(num_cores)

    # XLA jit_compile is NOT supported on Metal GPU — it silently falls back
    # to eager or crashes. Disable it when Metal is active.
    has_metal = is_apple_silicon and len(gpus) > 0
    xla_available = not has_metal

    info = {
        "is_apple_silicon": is_apple_silicon,
        "has_metal_gpu":    has_metal,
        "xla_available":    xla_available,
        "num_cores":        num_cores,
        "gpu_devices":      [g.name for g in gpus],
    }

    print("── Device Setup ──────────────────────────────")
    print(f"  Apple Silicon : {is_apple_silicon}")
    print(f"  Metal GPU     : {has_metal}  ({len(gpus)} device(s))")
    print(f"  XLA available : {xla_available}")
    print(f"  CPU cores     : {num_cores}")
    print("──────────────────────────────────────────────")
    return info
