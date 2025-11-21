"""Constants used across the application."""

# Model constants
MODEL_ID = "facebook/musicgen-small"
MAX_TOKENS_PER_SECOND = 50
MAX_TOTAL_TOKENS = 2048

# File constants
SETTINGS_FILE = "settings.json"
SAVED_PROMPTS_FILE = "saved_prompts.json"
OLLAMA_PROMPTS_FILE = "ollama_prompts.json"

# Path constants
TRAINING_DATA_PATH = "./training_data"
AUGMENTED_DATA_PATH = "./augmented_training_data"
GENERATED_AUDIO_PATH = "./generated_audio"
TRAINING_SCRIPTS_PATH = "./musicgen-dreamboothing"

# Audio constants
SUPPORTED_AUDIO_EXTS = {".wav", ".mp3", ".flac"}
DEFAULT_CAPTION = "tonetxo_style, electronic music, synth, drums"
AUDIO_TAGGER_MODELS = [
    "MIT/ast-finetuned-audioset-10-10-0.4593",
    "microsoft/speecht5_vc"
]

# Default values
DEFAULT_LORA_R = 8
DEFAULT_LORA_ALPHA = 16
DEFAULT_MAX_DURATION = 8
DEFAULT_TRAIN_SEED = 42
DEFAULT_INFERENCE_DURATION = 8
DEFAULT_GUIDANCE_SCALE = 3.0
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_K = 250
DEFAULT_TOP_P = 0.0