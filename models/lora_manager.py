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
    Load or unload a LoRA adapter efficiently. This function acts as a firewall,
    catching critical CUDA errors and resetting the model state to prevent a crash.
    """
    try:
        model = current_model_state.get("model", base_model)
        current_lora_path = current_model_state.get("lora_path")

        # Move the model to CPU to free VRAM
        if model is not None:
            model.to("cpu")
        torch.cuda.empty_cache()

        # CASE 1: Revert to base model (no LoRA selected)
        if not lora_files or all(f is None for f in lora_files):
            if isinstance(model, PeftModel):
                base_model_unloaded = model.merge_and_unload()
                logger.info("LoRA adapter unloaded. Reverting to base model.")
                if current_lora_path:
                    shutil.rmtree(current_lora_path, ignore_errors=True)
                
                if hasattr(base_model_unloaded, "peft_config"):
                    delattr(base_model_unloaded, "peft_config")
                    logger.info("Forcefully removed persistent peft_config.")

                return {"model": base_model_unloaded, "lora_path": None}, "✅ Modelo Base"
            else:
                return current_model_state, "✅ Modelo Base ya activo"

        # CASE 2: Load a new LoRA adapter
        lora_temp_dir = tempfile.mkdtemp()
        
        copied_files = False
        for fp in lora_files:
            src_path = fp.name if hasattr(fp, 'name') else (fp if isinstance(fp, str) else None)
            if src_path and os.path.exists(src_path):
                shutil.copy2(src_path, os.path.join(lora_temp_dir, os.path.basename(src_path)))
                copied_files = True
        
        if not copied_files:
            shutil.rmtree(lora_temp_dir)
            return current_model_state, "⚠️ No se proporcionaron archivos LoRA válidos."

        if isinstance(model, PeftModel):
            base_model_unloaded = model.merge_and_unload()
            logger.info("LoRA adapter merged and unloaded.")
            if current_lora_path:
                shutil.rmtree(current_lora_path, ignore_errors=True)
            
            if hasattr(base_model_unloaded, "peft_config"):
                delattr(base_model_unloaded, "peft_config")
                logger.info("Forcefully removed persistent peft_config.")
        else:
            base_model_unloaded = model

        logger.info(f"Loading LoRA from: {lora_temp_dir}")
        active_model = PeftModel.from_pretrained(base_model_unloaded, lora_temp_dir)
        
        return {"model": active_model, "lora_path": lora_temp_dir}, "✅ LoRA cargado"

    except torch.AcceleratorError as e:
        logger.error(f"Critical CUDA error caught in lora_manager. The CUDA context is likely corrupted. Error: {e}", exc_info=True)
        # --- FINAL RECOVERY MECHANISM ---
        # The CUDA context is unrecoverable. Do not attempt any more CUDA operations.
        # Return a None model to signal that the app is in a broken state.
        return {"model": None, "lora_path": None}, "❌ ERROR IRRECUPERABLE DE CUDA. Por favor, reinicia la aplicación."
    
    except Exception as e:
        logger.error(f"An unexpected error occurred in lora_manager: {e}", exc_info=True)
        return current_model_state, f"❌ Error inesperado en LoRA Manager: {str(e)[:100]}"