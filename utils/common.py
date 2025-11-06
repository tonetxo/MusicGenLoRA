"""Common utility functions."""
import numpy as np
import torch
import logging
from typing import Tuple

logger = logging.getLogger(__name__)

def normalize_audio_for_output(audio_data) -> np.ndarray:
    """Normalize audio data for output as WAV file."""
    if audio_data.ndim == 2 and audio_data.shape[0] <= 2:
        # If stereo channels are in rows, transpose to columns
        audio_data = audio_data.T
    elif audio_data.ndim > 2:
        # If there are multiple channels, take the first one
        audio_data = audio_data[0] if audio_data.shape[0] > 1 else audio_data.squeeze(0)
    
    # Convert to int16 format for WAV
    audio_data = np.clip(audio_data, -1.0, 1.0)  # Ensure values are in [-1, 1]
    audio_data = (audio_data * 32767).astype(np.int16)
    return audio_data

def ensure_tonetxo_style(prompt: str) -> str:
    """Ensure the tonetxo_style tag is present in the prompt for proper metadata interpretation."""
    if "tonetxo_style" not in prompt.lower():
        prompt = f"tonetxo_style, {prompt}"
    return prompt

def free_gpu_memory(model) -> str:
    """Free GPU memory by moving models to CPU and clearing cache."""
    try:
        if model is not None:
            model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            return "✅ Memoria GPU liberada correctamente."
        else:
            return "ℹ️ No hay GPU activa para liberar."
    except Exception as e:
        return f"❌ Error liberando memoria GPU: {str(e)}"