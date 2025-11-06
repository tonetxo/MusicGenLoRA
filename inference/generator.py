"""Music generation functionality."""
import torch
import numpy as np
from typing import Tuple, Any, Dict
import logging

from models.base_model import processor, base_model
from config.constants import MAX_TOKENS_PER_SECOND, MAX_TOTAL_TOKENS
from utils.common import normalize_audio_for_output, ensure_tonetxo_style

logger = logging.getLogger(__name__)

def generate_music_with_state(
    current_state: Dict[str, Any], 
    lora_path_from_file_input: list, 
    prompt: str, 
    duration: float, 
    seed: int, 
    guidance: float, 
    temp: float, 
    topk: int, 
    topp: float
) -> Tuple[Dict[str, Any], str, Tuple[int, np.ndarray]]:
    """Generate music with state management."""
    # Import switch_model_and_state here to avoid circular imports
    from models.lora_manager import switch_model_and_state
    current_state, switch_status = switch_model_and_state(lora_path_from_file_input, current_state)
    active_model = current_state["model"]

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
    
    # Post-processing and cleanup
    active_model.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    audio_np = audio_codes[0].cpu().numpy()
    audio_np = normalize_audio_for_output(audio_np)
    
    return current_state, f"✅ Generado ({switch_status.replace('✅', '').strip()})", (32000, audio_np)