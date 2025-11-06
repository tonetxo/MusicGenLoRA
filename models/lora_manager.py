"""LoRA model loading/unloading management."""
import os
import shutil
import tempfile
from typing import Any, Dict, List, Tuple
import torch
from peft import PeftModel
import logging

from models.base_model import base_model

logger = logging.getLogger(__name__)

def switch_model_and_state(
    lora_files: List[str], 
    current_model_state: Dict[str, Any]
) -> Tuple[Dict[str, Any], str]:
    """
    Load or unload a LoRA adapter efficiently without reloading the base model.
    Handles the model state to avoid redundant operations.
    """
    model = current_model_state.get("model", base_model)
    current_lora_path = current_model_state.get("lora_path")

    try:
        # Move the model to CPU to free VRAM
        if model is not None:
            model.to("cpu")
        torch.cuda.empty_cache()

        # CASE 1: Revert to base model (no LoRA selected)
        if not lora_files or all(f is None for f in lora_files):
            if isinstance(model, PeftModel):
                # Properly unload the adapter and return to base model
                base_model_unloaded = model.unload()
                logger.info("LoRA adapter unloaded. Reverting to base model.")
                # Clean up previous LoRA directory
                if current_lora_path:
                    shutil.rmtree(current_lora_path, ignore_errors=True)
                return {"model": base_model_unloaded, "lora_path": None}, "✅ Modelo Base"
            else:
                # Already on base model, do nothing
                return current_model_state, "✅ Modelo Base ya activo"

        # CASE 2: Load a new LoRA adapter
        lora_temp_dir = tempfile.mkdtemp()
        
        # Copy LoRA files to temp directory
        copied_files = False
        for fp in lora_files:
            src_path = fp.name if hasattr(fp, 'name') else (fp if isinstance(fp, str) else None)
            if src_path and os.path.exists(src_path):
                shutil.copy2(src_path, os.path.join(lora_temp_dir, os.path.basename(src_path)))
                copied_files = True
        
        if not copied_files:
            shutil.rmtree(lora_temp_dir)
            return current_model_state, "⚠️ No se proporcionaron archivos LoRA válidos."

        # Ensure we're working with the base model before applying new LoRA
        if isinstance(model, PeftModel):
            base_model_unloaded = model.unload()
            if current_lora_path:
                shutil.rmtree(current_lora_path, ignore_errors=True)
        else:
            base_model_unloaded = model

        # Load the new LoRA on the base model
        logger.info(f"Loading LoRA from: {lora_temp_dir}")
        active_model = PeftModel.from_pretrained(base_model_unloaded, lora_temp_dir)
        
        return {"model": active_model, "lora_path": lora_temp_dir}, "✅ LoRA cargado"

    except Exception as e:
        logger.error(f"Error changing model/LoRA: {e}", exc_info=True)
        # Try to restore to safe state (base model)
        try:
            if isinstance(model, PeftModel):
                base_model_restored = model.unload()
            else:
                base_model_restored = model
        except:
            # If unloading fails, try to reload the base model
            from transformers import AutoProcessor, MusicgenForConditionalGeneration
            from config.constants import MODEL_ID
            base_model_restored = MusicgenForConditionalGeneration.from_pretrained(
                MODEL_ID, 
                torch_dtype=torch.float16
            ).to("cpu")

        # Clean up any existing LoRA path on error
        if current_lora_path:
            shutil.rmtree(current_lora_path, ignore_errors=True)

        return {"model": base_model_restored, "lora_path": None}, f"❌ Error LoRA: {str(e)[:100]}"