"""Music generation functionality."""
import torch
import numpy as np
from typing import Tuple, Any, Dict
import logging

from models.base_model import processor, base_model
from config.constants import MAX_TOKENS_PER_SECOND, MAX_TOTAL_TOKENS
from utils.common import normalize_audio_for_output, ensure_tonetxo_style

logger = logging.getLogger(__name__)

def generate_music(
    active_model: Any,
    prompt: str,
    duration: float,
    seed: int,
    guidance: float,
    temp: float,
    topk: int,
    topp: float
) -> Tuple[str, Tuple[int, np.ndarray]]:
    """Generate music using the provided model and parameters."""
    if active_model is None:
        return "❌ Modelo no disponible. Por favor, reinicia la aplicación.", None
    try:
        # Prepare the prompt and generation parameters
        prompt = ensure_tonetxo_style(prompt)
        
        active_model = active_model.to("cuda")
        if seed != -1:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        inputs = processor(text=[prompt], return_tensors="pt").to("cuda")
        
        # Calculate max tokens for desired duration
        max_tokens = min(int(duration * MAX_TOKENS_PER_SECOND), MAX_TOTAL_TOKENS)
        
        # Generate audio
        with torch.no_grad():
            audio_codes = active_model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=True,
                guidance_scale=guidance,
                temperature=temp,
                top_k=topk if topk > 0 else 250,
                top_p=topp if topp > 0 else None,
            )
        
        audio_np = audio_codes[0].cpu().numpy()
        audio_np = normalize_audio_for_output(audio_np)
        
        # Cleanup on success
        active_model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        return "✅ Generado", (32000, audio_np)

    except torch.AcceleratorError as e:
        logger.error(f"CUDA assertion failed during generation: {e}")
        logger.error("This is likely caused by an unstable or overfitted LoRA producing NaN/Inf values.")
        # Don't try to clean up, the model state is corrupted.
        return "❌ Error: El LoRA cargado es inestable y produjo un error de CUDA. Prueba con otro checkpoint o re-entrénalo.", None
    
    except Exception as e:
        logger.error(f"An unexpected error occurred during music generation: {e}", exc_info=True)
        # Try to clean up safely
        try:
            active_model.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as cleanup_e:
            logger.error(f"Failed to cleanup after an error: {cleanup_e}")
        
        return f"❌ Error inesperado durante la generación: {str(e)}", None