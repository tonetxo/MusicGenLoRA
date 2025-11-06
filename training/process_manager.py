"""Training process management."""
import os
import signal
import subprocess
from typing import Optional

import logging

logger = logging.getLogger(__name__)

current_training_process: Optional[subprocess.Popen] = None

def interrupt_training() -> str:
    """Interrupt the current training process if running."""
    global current_training_process
    if current_training_process and current_training_process.poll() is None:
        try:
            os.killpg(os.getpgid(current_training_process.pid), signal.SIGTERM)
            current_training_process = None
            return "🛑 Entrenamiento interrumpido por el usuario."
        except Exception as e:
            return f"⚠️ Error al interrumpir: {str(e)}"
    return "No hay ningún entrenamiento en curso para interrumpir."

def set_current_process(process: subprocess.Popen) -> None:
    """Set the current training process for management."""
    global current_training_process
    current_training_process = process

def get_current_process() -> Optional[subprocess.Popen]:
    """Get the current training process."""
    return current_training_process