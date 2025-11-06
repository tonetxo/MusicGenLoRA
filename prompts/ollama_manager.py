"""Ollama integration functionality."""
import json
import os
import subprocess
import logging
from datetime import datetime
from typing import List, Dict, Any
import requests
from config.constants import OLLAMA_PROMPTS_FILE

logger = logging.getLogger(__name__)

class OllamaPromptManager:
    def __init__(self, prompts_file: str = OLLAMA_PROMPTS_FILE):
        self.prompts_file = prompts_file
        self.prompts = self.load_prompts()
        
        # Add default templates if file doesn't exist or is empty
        if not self.prompts:
            self.add_default_templates()
    
    def add_default_templates(self) -> None:
        """Add default templates for users to get started"""
        default_templates = [
            {
                "name": "Predeterminado",
                "template": "You are an expert music-prompt writer. Always ensure 'tonetxo_style' is included in the generated prompt. Improve and translate to English for MusicGen: \\\"{prompt}\\\"",
                "created": datetime.now().isoformat(),
                "default": True
            },
            {
                "name": "Creativo",
                "template": "As a creative music prompt engineer, transform the following natural language prompt into an inspiring, detailed description for MusicGen AI. Make it more vivid and descriptive, and ensure 'tonetxo_style' is included: \\\"{prompt}\\\". Focus on rich textures and emotional depth.",
                "created": datetime.now().isoformat(),
                "default": True
            },
            {
                "name": "Técnico",
                "template": "You are a technical music production expert. Analyze and enhance the following prompt for MusicGen, focusing on technical aspects like instrumentation, genre, and production quality. Ensure 'tonetxo_style' is included in the output. Prompt: \\\"{prompt}\\\". Provide a technically detailed, professional music generation instruction.",
                "created": datetime.now().isoformat(),
                "default": True
            }
        ]
        
        self.prompts = default_templates
        self.save_prompts()
    
    def load_prompts(self) -> List[Dict[str, Any]]:
        if os.path.exists(self.prompts_file):
            try:
                with open(self.prompts_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, UnicodeDecodeError, FileNotFoundError):
                pass
        return []
    
    def save_prompts(self) -> None:
        with open(self.prompts_file, "w", encoding="utf-8") as f:
            json.dump(self.prompts, f, indent=4, ensure_ascii=False)
    
    def update_prompt(self, name: str, template: str) -> str:
        for p in self.prompts:
            if p["name"] == name:
                p["template"] = template
                break
        else:
            self.prompts.append({
                "name": name, 
                "template": template, 
                "created": datetime.now().isoformat(),
                "default": False  # Mark as user-defined
            })
        self.save_prompts()
        return f"Plantilla Ollama '{name}' guardada."
    
    def delete_prompt(self, name: str) -> str:
        before = len(self.prompts)
        self.prompts = [p for p in self.prompts if p["name"] != name]
        if len(self.prompts) < before:
            self.save_prompts()
            return f"Plantilla Ollama '{name}' eliminada."
        return "No encontrado."
    
    def get_prompt_template(self, name: str) -> str:
        for p in self.prompts:
            if p["name"] == name:
                return p["template"]
        return ""
    
    def get_prompt_names(self) -> List[str]:
        return sorted([p["name"] for p in self.prompts])


class OllamaIntegration:
    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
    
    def get_available_models(self) -> List[str]:
        try:
            r = self.session.get(f"{self.base_url}/api/tags", timeout=5)
            r.raise_for_status()  # Raises an HTTPError for bad responses
            return [m["name"] for m in r.json().get("models", [])] if r.status_code == 200 else []
        except requests.exceptions.RequestException as e:
            logger.error(f"Error connecting to Ollama: {e}")
            return ["Error: No se pudo conectar a Ollama"]
        except (KeyError, ValueError) as e:
            logger.error(f"Error parsing Ollama response: {e}")
            return ["Error: No se pudo conectar a Ollama"]
    
    def enhance_and_translate_prompt(
        self, 
        model_name: str, 
        base_prompt: str, 
        prompt_template: str = None
    ) -> str:
        if not base_prompt.strip(): 
            return "Prompt vacío"
        
        # Process the prompt to ensure it includes tonetxo_style
        processed_prompt = base_prompt
        if "tonetxo_style" not in processed_prompt.lower():
            processed_prompt = f"tonetxo_style, {processed_prompt}"
        
        # Use the template if provided, otherwise use default
        if prompt_template:
            # Replace {prompt} placeholder in the template with the actual prompt
            ollama_prompt = prompt_template.replace("{prompt}", processed_prompt)
        else:
            # Default template if no custom template is provided
            ollama_prompt = f"You are an expert music-prompt writer. Always ensure 'tonetxo_style' is included in the generated prompt. Improve and translate to English for MusicGen: \\\"{processed_prompt}\\\""
        
        try:
            r = self.session.post(
                f"{self.base_url}/api/generate", 
                json={"model": model_name, "prompt": ollama_prompt, "stream": False}, 
                timeout=60
            )
            r.raise_for_status()
            out = r.json().get("response", "").strip().replace('"', "")
            # Ensure tonetxo_style is included in the output
            if "tonetxo_style" not in out.lower():
                out = f"tonetxo_style, {out}"
            return out[0].upper() + out[1:] if out else processed_prompt
        except requests.exceptions.RequestException as e:
            logger.error(f"Error connecting to Ollama: {e}")
            return "Error en Ollama"
        except (KeyError, ValueError) as e:
            logger.error(f"Error parsing Ollama response: {e}")
            return "Error en Ollama"
    
    def unload_ollama_model(self, model_name: str) -> str:
        try:
            result = subprocess.run(
                ["ollama", "stop", model_name],
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode == 0:
                return f"✅ Modelo Ollama '{model_name}' descargado de la memoria."
            else:
                return f"⚠️ No se pudo descargar el modelo '{model_name}': {result.stderr}"
        except FileNotFoundError:
            return "❌ Comando 'ollama' no encontrado."
        except Exception as e:
            return f"⚠️ Error al descargar modelo Ollama: {str(e)}"