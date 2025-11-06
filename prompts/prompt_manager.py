"""Prompt management functionality."""
import json
import os
import logging
from datetime import datetime
from typing import List, Dict, Any

from config.constants import SAVED_PROMPTS_FILE

logger = logging.getLogger(__name__)

class PromptManager:
    def __init__(self, prompts_file: str = SAVED_PROMPTS_FILE):
        self.prompts_file = prompts_file
        self.prompts = self.load_prompts()

    def load_prompts(self) -> List[Dict[str, Any]]:
        if os.path.exists(self.prompts_file):
            try:
                with open(self.prompts_file, "r", encoding="utf-8") as f:
                    loaded_prompts = json.load(f)
                    # Ensure all prompts have "tonetxo_style" in them
                    for prompt in loaded_prompts:
                        if "tonetxo_style" not in prompt["text"].lower():
                            prompt["text"] = f"tonetxo_style, {prompt['text']}"
                    return loaded_prompts
            except (json.JSONDecodeError, UnicodeDecodeError, FileNotFoundError) as e:
                logger.warning(f"Could not load prompts file {self.prompts_file}: {e}")
                return []
        return []

    def save_prompts(self) -> None:
        with open(self.prompts_file, "w", encoding="utf-8") as f:
            json.dump(self.prompts, f, indent=4, ensure_ascii=False)

    def update_prompt(self, name: str, text: str) -> str:
        # Ensure tonetxo_style is included in the prompt
        if "tonetxo_style" not in text.lower():
            text = f"tonetxo_style, {text}"
        
        for p in self.prompts:
            if p["name"] == name:
                p["text"] = text
                break
        else:
            self.prompts.append({
                "name": name, 
                "text": text, 
                "created": datetime.now().isoformat()
            })
        self.save_prompts()
        return f"Prompt '{name}' guardado."

    def delete_prompt(self, name: str) -> str:
        before = len(self.prompts)
        self.prompts = [p for p in self.prompts if p["name"] != name]
        if len(self.prompts) < before:
            self.save_prompts()
            return f"Prompt '{name}' eliminado."
        return "No encontrado."

    def get_prompt_text(self, name: str) -> str:
        return next((p["text"] for p in self.prompts if p["name"] == name), "")

    def get_prompt_names(self) -> List[str]:
        return sorted([p["name"] for p in self.prompts])