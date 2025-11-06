"""Metadata generation functionality."""
import os
import json
from pathlib import Path
from typing import Dict, Any
import librosa
import logging
from tqdm import tqdm

from captioning import AudioTagger

logger = logging.getLogger(__name__)

# Initialize tagger for use in metadata generation
try:
    tagger = AudioTagger()
    tagger_loaded = tagger.load_model()
    tagger_loaded = "Error" not in tagger_loaded
except Exception as e:
    logger.warning(f"Could not load AudioTagger model: {e}")
    tagger_loaded = False

def _extract_description(raw, audio_path=None) -> Dict[str, Any]:
    """Extract description from raw tagger output or string."""
    result = {
        "description": "electronic music, synth, drums", 
        "bpm": "", 
        "genre": "electronic", 
        "moods": []
    }
    desc = ""
    if isinstance(raw, dict):
        if "caption" in raw and raw["caption"]:
            desc = raw["caption"]
        elif "labels" in raw and raw["labels"]:
            labels = raw["labels"]
            if labels:
                main_labels = [label.get("cleaned_label", label["label"]) 
                             for label in labels[:4] if label.get("confidence", 0) > 0.1]
                if main_labels:
                    desc = ", ".join(main_labels)
    elif isinstance(raw, str):
        desc = raw
    if not desc or desc == "audio caption placeholder":
        desc = "electronic music, synth, drums"
    if "tonetxo_style" not in desc.lower():
        desc = f"tonetxo_style, {desc}"
    result["description"] = desc
    if audio_path and os.path.exists(audio_path):
        try:
            y, sr = librosa.load(audio_path, sr=None, mono=True)
            tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
            result["bpm"] = str(round(float(tempo))) if tempo > 0 else ""
        except Exception as e:
            logger.warning(f"No se pudo calcular BPM para {audio_path}: {e}")
    return result

def generate_metadata(dataset_dir: str, min_duration: float = 5.0, max_duration: float = 60.0) -> str:
    """Generate metadata.jsonl file for the dataset."""
    if not tagger_loaded: 
        return "❌ AudioTagger no disponible"
    root = Path(dataset_dir)
    if not root.is_dir(): 
        return f"❌ Ruta inválido: {dataset_dir}"
    exts = {".wav", ".mp3", ".flac"}
    audio_files = [p for p in root.iterdir() if p.suffix.lower() in exts]
    if not audio_files: 
        return "⚠️ No hay audios"
    
    # Remove old metadata.jsonl if it exists to avoid interference
    old_metadata_path = root / "metadata.jsonl"
    if old_metadata_path.exists():
        try:
            old_metadata_path.unlink()  # Remove the old file
            logger.info(f"Removed old metadata file: {old_metadata_path}")
        except OSError as e:
            logger.warning(f"Could not remove old metadata file {old_metadata_path}: {e}")
    
    out_path = root / "metadata.jsonl"
    with out_path.open("w", encoding="utf-8") as out_f:
        for audio_path in tqdm(audio_files, desc="Generando metadata"):
            try:
                y, sr = librosa.load(str(audio_path), sr=None)
                duration = float(librosa.get_duration(y=y, sr=sr))
                
                # Skip files that are too short or too long
                if duration < min_duration or duration > max_duration:
                    logger.info(f"Skipping {audio_path.name} (duration: {duration:.2f}s) - outside range [{min_duration}s, {max_duration}s]")
                    continue
                    
            except:
                sr, duration = 44100, 0.0
            
            try:
                raw_res = tagger.process_audio_file(str(audio_path))
            except Exception as e:
                logger.warning(f"Error processing audio file for captioning: {e}")
                raw_res = {}
            
            audio_info = _extract_description(raw_res, str(audio_path))
            raw_desc = audio_info["description"].replace("Audio containing ", "")
            full_desc = raw_desc
            caption_dict = {
                "key": "",
                "artist": "Tonetxo",
                "sample_rate": int(sr),
                "file_extension": audio_path.suffix.lstrip("."),
                "description": full_desc,
                "keywords": "",
                "duration": round(duration, 2),
                "bpm": audio_info["bpm"],
                "genre": audio_info["genre"],
                "title": audio_path.stem.replace("_", " ").title(),
                "name": audio_path.stem,
                "instrument": "Mix",
                "moods": audio_info["moods"],
                "file_name": audio_path.name,
                "audio_filepath": str(audio_path.resolve())
            }
            out_f.write(json.dumps(caption_dict, ensure_ascii=False) + "\n")
    return f"✅ metadata.jsonl creado en: {out_path} (filtered to [{min_duration}s, {max_duration}s])"

def postprocess_descriptions(
    dataset_path: str, 
    use_ollama: bool = True, 
    ollama_model: str = None
) -> str:
    """Improve descriptions in metadata.jsonl for consistency and richness."""
    import time
    
    metadata_path = Path(dataset_path) / "metadata.jsonl"
    if not metadata_path.exists():
        return f"❌ No se encontró metadata.jsonl en {dataset_path}"
    
    # Read the current metadata
    entries = []
    with open(metadata_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                entries.append(json.loads(line))
    
    if not entries:
        return "❌ No hay entradas en el metadata para procesar"
    
    yield f"📊 Cargando {len(entries)} entradas de metadata..."
    
    # Group entries by original file (based on the base name)
    grouped_entries = {}
    for entry in entries:
        # Extract the base name of the original file from the chunk
        original_name = "_".join(entry["name"].split("_")[:-2]) if "_chunk_" in entry["name"] else entry["name"]
        if original_name not in grouped_entries:
            grouped_entries[original_name] = []
        grouped_entries[original_name].append(entry)
    
    yield f"📋 Identificados {len(grouped_entries)} grupos de archivos originales"
    
    # Process each group of chunks from the same original file
    updated_count = 0
    total_groups = len(grouped_entries)
    processed_groups = 0
    
    # Import ollama integration here to avoid circular imports
    from prompts.ollama_manager import OllamaIntegration
    ollama = OllamaIntegration()
    
    for original_name, chunk_entries in grouped_entries.items():
        processed_groups += 1
        yield f"🔄 Procesando grupo {processed_groups}/{total_groups}: {original_name} ({len(chunk_entries)} chunks)"
        
        # Take the most detailed description as base (usually from the first chunk)
        best_description = chunk_entries[0]["description"]  # Start with the first chunk
        
        # Find the most detailed description among all chunks
        for entry in chunk_entries:
            if len(entry["description"]) > len(best_description):
                best_description = entry["description"]
        
        # If using Ollama, improve the base description
        if use_ollama and ollama_model:
            try:
                # More specific template for concise musical descriptions
                ollama_template = "Generate only a clean MusicGen prompt in English that includes 'tonetxo_style' at the beginning. Focus on instruments, genre, mood, and production style. Keep it concise and specific: \\\"{prompt}\\\". Output only the prompt, nothing else. Do not include any explanations, translations, or formatting."
                enhanced_description = ollama.enhance_and_translate_prompt(
                    ollama_model, best_description, ollama_template
                )
                if enhanced_description and "Error" not in enhanced_description:
                    # Clean any extra content that Ollama might have included
                    import re
                    # Look for possible response formats and extract only the description
                    if "**" in enhanced_description or "Final Answer:" in enhanced_description:
                        # Extract only the main prompt part
                        lines = enhanced_description.split('\n')
                        main_prompt = []
                        for line in lines:
                            if line.strip() and not any(marker in line for marker in ['**', 'Final Answer:', 'Option', 'Translation:', 'Justification:', '- The']):
                                if line.strip() not in ['```', '```', '```', '```']:  # Ignore code blocks
                                    main_prompt.append(line.strip())
                        enhanced_description = '. '.join(main_prompt).strip()
                    
                    # Ensure 'tonetxo_style' is included at the beginning
                    if "tonetxo_style" not in enhanced_description.lower():
                        enhanced_description = f"tonetxo_style, {enhanced_description}"
                    
                    # Clean the description of possible additional explanations
                    if "tonetxo_style, **" in enhanced_description or "**" in enhanced_description:
                        # Remove formatting markers
                        enhanced_description = re.sub(r'\*\*.*?\*\*', '', enhanced_description)  # Remove **text**
                        enhanced_description = re.sub(r'```.*?```', '', enhanced_description, flags=re.DOTALL)  # Remove code blocks
                        enhanced_description = enhanced_description.replace("Option 1:", "").replace("Option 2:", "").replace("Option 3:", "")
                        enhanced_description = enhanced_description.replace("Translation:", "").replace("Justification:", "")
                        enhanced_description = enhanced_description.strip()
                    
                    best_description = enhanced_description
                else:
                    yield f"⚠️ Ollama no pudo mejorar la descripción para {original_name}, usando la original"
            except Exception as e:
                logger.warning(f"Error using Ollama to improve descriptions: {e}")
                yield f"⚠️ Error with Ollama for {original_name}: {str(e)[:50]}..., using original"
        
        # Apply the best description to all chunks from the same original file
        for entry in chunk_entries:
            # Preserve 'tonetxo_style' and apply the improved description
            if "tonetxo_style" not in best_description.lower():
                best_description = f"tonetxo_style, {best_description}"
            
            entry["description"] = best_description
            updated_count += 1
        
        # Small pause to not overload Ollama if enabled
        if use_ollama:
            time.sleep(0.1)
    
    # Save the updated metadata
    backup_path = metadata_path.with_suffix('.jsonl.backup')
    import shutil
    shutil.copy2(metadata_path, backup_path)  # Create backup
    
    yield f"💾 Guardando {updated_count} descripciones actualizadas..."
    
    with open(metadata_path, 'w', encoding='utf-8') as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
    
    yield f"✅ {updated_count} descripciones actualizadas en {dataset_path}/metadata.jsonl (backup en {backup_path})"