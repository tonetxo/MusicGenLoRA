"""Ollama client interface."""
# This module will primarily import and re-export the OllamaIntegration
# from the prompts module to provide a clean interface
from prompts.ollama_manager import OllamaIntegration, OllamaPromptManager

# Re-export for cleaner imports
OllamaClient = OllamaIntegration