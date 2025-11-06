import json
import os
from typing import Dict, Any
import logging

from .constants import SETTINGS_FILE

from .constants import (
    DEFAULT_LORA_R, DEFAULT_LORA_ALPHA, DEFAULT_MAX_DURATION, DEFAULT_TRAIN_SEED,
    DEFAULT_INFERENCE_DURATION, DEFAULT_GUIDANCE_SCALE, DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K, DEFAULT_TOP_P
)

def load_settings() -> Dict[str, Any]:
    """Load settings from the settings.json file with defaults."""
    defaults = {
        "dataset_path": "",
        "output_dir": "./mi_lora_final",
        "epochs": 15,
        "lr": 0.0001,
        "lr_scheduler": "linear",
        "weight_decay": 0.01,
        "max_duration": DEFAULT_MAX_DURATION,
        "lora_r": DEFAULT_LORA_R,
        "lora_alpha": DEFAULT_LORA_ALPHA,
        "train_seed": DEFAULT_TRAIN_SEED,
        "inference_prompt": "tonetxo_style, synthwave",
        "inference_duration": DEFAULT_INFERENCE_DURATION,
        "inference_seed": -1,
        "guidance_scale": DEFAULT_GUIDANCE_SCALE,
        "temperature": DEFAULT_TEMPERATURE,
        "top_k": DEFAULT_TOP_K,
        "top_p": DEFAULT_TOP_P,
        "ollama_model": "",
        "lora_path": "",
    }
    
    if os.path.exists(SETTINGS_FILE):
        try:
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                overrides = json.load(f)
                defaults.update(overrides)
        except (json.JSONDecodeError, UnicodeDecodeError, FileNotFoundError) as e:
            logger.warning(f"Could not load settings file {SETTINGS_FILE}: {e}")
        except Exception as e:
            logger.warning(f"Unexpected error loading settings: {e}")
    
    return defaults

def save_settings(settings: Dict[str, Any]) -> None:
    """Save settings to the settings.json file."""
    with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=4, ensure_ascii=False)