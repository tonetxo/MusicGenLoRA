"""Base model management for MusicGen."""
import torch
from transformers import AutoProcessor, MusicgenForConditionalGeneration

from config.constants import MODEL_ID

# Initialize base model and processor
processor = AutoProcessor.from_pretrained(MODEL_ID)
base_model = MusicgenForConditionalGeneration.from_pretrained(
    MODEL_ID, 
    torch_dtype=torch.float16
)
base_model.to("cpu")