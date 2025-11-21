"""Audio utility functions for inference."""
import os
from datetime import datetime
import numpy as np
import soundfile as sf
import logging

from config.constants import GENERATED_AUDIO_PATH

logger = logging.getLogger(__name__)

def save_generated_audio(audio_data, output_dir: str = GENERATED_AUDIO_PATH):
    """Save generated audio to a file."""
    if not audio_data: 
        return "❌ No hay audio"
    try:
        sr, audio_np = audio_data
    except (ValueError, TypeError):
        return "❌ Formato de audio inválido"
    
    if audio_np is None or len(audio_np) == 0: 
        return "❌ Audio vacío"
    
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(output_dir, f"musicgen_{timestamp}.wav")
    
    try:
        # Ensure audio has proper format for saving
        if audio_np.ndim == 2:
            # Limit to stereo (2 channels max)
            if audio_np.shape[1] > 2:
                audio_np = audio_np[:, :2]
            elif audio_np.shape[0] > 2:  # If channels are in rows
                audio_np = audio_np[:2, :].T
        # Convert to appropriate format if needed
        if audio_np.dtype != np.int16:
            audio_np = (audio_np * 32767).astype(np.int16)
        
        sf.write(filepath, audio_np, sr)
        return f"✅ Guardado: {filepath}"
    except Exception as e:
        logger.error(f"Error saving audio file: {e}")
        return f"❌ Error: {e}"