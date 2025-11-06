"""Dataset processing functionality: chunking, augmentation."""
import os
import shutil
import json
from pathlib import Path
from typing import List
import numpy as np
import librosa
import soundfile as sf
import logging
from tqdm import tqdm

from captioning import AudioTagger

logger = logging.getLogger(__name__)

# Initialize tagger for use in dataset processing
try:
    tagger = AudioTagger()
    tagger_loaded = tagger.load_model()
    tagger_loaded = "Error" not in tagger_loaded
except Exception as e:
    logger.warning(f"Could not load AudioTagger model: {e}")
    tagger_loaded = False

def chunk_dataset(
    input_dataset_path: str, 
    output_dataset_path: str, 
    chunk_duration: float = 30.0
) -> str:
    """Divide audio files into smaller segments for training."""
    input_path = Path(input_dataset_path)
    output_path = Path(output_dataset_path)
    chunked_audio_dir = output_path / "chunked_audio"
    
    if not input_path.is_dir():
        return f"❌ Directorio de entrada inválido: {input_dataset_path}"
    
    # Get all audio files in the input directory
    exts = {".wav", ".mp3", ".flac"}
    audio_files = [p for p in input_path.iterdir() if p.suffix.lower() in exts]
    if not audio_files:
        return f"❌ No se encontraron archivos de audio en {input_dataset_path}"
    
    # Clean up old chunked dataset if it exists to avoid interference
    if output_path.exists() and output_path.is_dir():
        try:
            shutil.rmtree(output_path)
            logger.info(f"Removed old chunked dataset: {output_path}")
        except OSError as e:
            logger.warning(f"Could not remove old chunked dataset {output_path}: {e}")
    
    try:
        output_path.mkdir(parents=True, exist_ok=True)
        chunked_audio_dir.mkdir(exist_ok=True)
    except Exception as e:
        return f"❌ Error creando directorio de salida: {e}"
    
    total_chunks = 0
    new_metadata_path = output_path / "metadata.jsonl"
    
    try:
        with open(new_metadata_path, 'w', encoding='utf-8') as f_out:
            for audio_file in tqdm(audio_files, desc="Procesando archivos"):
                try:
                    # Load the audio file to get its duration
                    y, sr = librosa.load(str(audio_file), sr=None, mono=True)
                    total_duration = librosa.get_duration(y=y, sr=sr)
                    
                    # Calculate number of chunks needed based on specified duration
                    num_chunks = max(1, int(total_duration // chunk_duration) + (1 if total_duration % chunk_duration > 0 else 0))
                    
                    for i in range(num_chunks):
                        start_time = i * chunk_duration
                        end_time = min((i + 1) * chunk_duration, total_duration)
                        
                        # Extract the chunk
                        start_sample = int(start_time * sr)
                        end_sample = int(end_time * sr)
                        chunk_y = y[start_sample:end_sample]
                        
                        # Create filename for the chunk
                        chunk_filename = f"{audio_file.stem}_chunk_{i+1:03d}.wav"
                        chunk_path = chunked_audio_dir / chunk_filename
                        
                        # Save the chunk
                        sf.write(str(chunk_path), chunk_y, sr)
                        
                        # To avoid AudioTagger's internal chunking (which uses 10s chunks), 
                        # process a larger chunk if needed for description or use original file's description
                        # First, try to get description from original file if it's the first chunk
                        if i == 0:  # Get description from original file for the first chunk
                            original_raw_res = {}
                            if tagger_loaded:
                                try:
                                    original_raw_res = tagger.process_audio_file(str(audio_file))
                                except Exception as e:
                                    logger.warning(f"Error processing original file for captioning: {e}")
                            
                            from data.metadata_generator import _extract_description
                            audio_info = _extract_description(original_raw_res, str(audio_file))
                        else:  # For subsequent chunks, use a simple approach to avoid AudioTagger's internal chunking
                            # Just reuse the description from the original file
                            # Since all chunks from the same file should have similar characteristics
                            audio_info = {
                                "description": "tonetxo_style, electronic music, synth",  # Default with tonetxo_style
                                "bpm": "", 
                                "genre": "electronic", 
                                "moods": []
                            }
                        
                        raw_desc = audio_info["description"].replace("Audio containing ", "")
                        full_desc = raw_desc
                        
                        # Calculate actual chunk duration
                        chunk_actual_duration = end_time - start_time
                        
                        # Create metadata entry for this chunk
                        chunk_metadata = {
                            "key": "",
                            "artist": "Tonetxo",
                            "sample_rate": int(sr),
                            "file_extension": "wav",
                            "description": full_desc,
                            "keywords": "",
                            "duration": round(chunk_actual_duration, 2),
                            "bpm": audio_info["bpm"],
                            "genre": audio_info["genre"],
                            "title": f"{audio_file.stem} Chunk {i+1}",
                            "name": f"{audio_file.stem}_chunk_{i+1:03d}",
                            "instrument": "Mix",
                            "moods": audio_info["moods"],
                            "file_name": chunk_filename,
                            "audio_filepath": str(chunk_path.resolve())
                        }
                        
                        f_out.write(json.dumps(chunk_metadata, ensure_ascii=False) + '\n')
                        total_chunks += 1
                
                except Exception as e:
                    logger.error(f"Error procesando archivo {audio_file}: {e}")
                    continue
        
        return f"✅ Dataset troceado: {total_chunks} segmentos de ~{chunk_duration}s en {output_path}"
    
    except Exception as e:
        return f"❌ Error en troceado: {str(e)}"


def augment_dataset_simple(input_dataset_path: str, output_dataset_path: str) -> str:
    """Simple audio augmentation functionality."""
    from pathlib import Path
    import shutil
    import json
    
    input_path = Path(input_dataset_path)
    output_path = Path(output_dataset_path)
    augmented_audio_dir = output_path / "augmented_audio"
    if not input_path.is_dir():
        return f"❌ Directorio de entrada inválido: {input_dataset_path}"
    metadata_file = input_path / "metadata.jsonl"
    if not metadata_file.exists():
        return f"❌ No se encontró 'metadata.jsonl' en {input_dataset_path}"
    
    # Clean up old augmented dataset if it exists to avoid interference
    if output_path.exists() and output_path.is_dir():
        try:
            # Remove the entire output directory and recreate it
            shutil.rmtree(output_path)
            logger.info(f"Removed old augmented dataset: {output_path}")
        except OSError as e:
            logger.warning(f"Could not remove old augmented dataset {output_path}: {e}")
    
    try:
        output_path.mkdir(parents=True, exist_ok=True)
        augmented_audio_dir.mkdir(exist_ok=True)
    except Exception as e:
        return f"❌ Error creando directorio de salida: {e}"
    
    def simple_augment_audio(y, sr, filename_prefix):
        augmented_samples = []
        try:
            augmented_samples.append((librosa.effects.pitch_shift(y, sr=sr, n_steps=-1), sr, f"{filename_prefix}_pitch_down1"))
            augmented_samples.append((librosa.effects.pitch_shift(y, sr=sr, n_steps=1), sr, f"{filename_prefix}_pitch_up1"))
        except Exception as e:
            logger.warning(f"Pitch shifting failed: {e}")
            pass
        augmented_samples.append((np.clip(y * 0.9, -1.0, 1.0), sr, f"{filename_prefix}_vol_down"))
        augmented_samples.append((np.clip(y * 1.1, -1.0, 1.0), sr, f"{filename_prefix}_vol_up"))
        try:
            augmented_samples.append((librosa.effects.time_stretch(y, rate=0.9), sr, f"{filename_prefix}_stretch_slow"))
            augmented_samples.append((librosa.effects.time_stretch(y, rate=1.1), sr, f"{filename_prefix}_stretch_fast"))
        except Exception as e:
            logger.warning(f"Time stretching failed: {e}")
            pass
        try:
            noise = np.random.randn(len(y))
            y_noise = y + 0.005 * noise
            augmented_samples.append((np.clip(y_noise, -1.0, 1.0), sr, f"{filename_prefix}_noise"))
        except Exception as e:
            logger.warning(f"Noise augmentation failed: {e}")
            pass
        return augmented_samples
    
    total_samples = 0
    new_metadata_path = output_path / "metadata.jsonl"
    try:
        with open(metadata_file, 'r', encoding='utf-8') as f_in, \
             open(new_metadata_path, 'w', encoding='utf-8') as f_out:
            original_lines = [line.strip() for line in f_in if line.strip()]
            for line in original_lines:
                try:
                    data = json.loads(line)
                    original_audio_path = Path(data['audio_filepath'])
                    if not original_audio_path.exists():
                        continue
                    original_filename = data['file_name']
                    new_audio_path_obj = augmented_audio_dir / original_filename
                    shutil.copy2(original_audio_path, new_audio_path_obj)
                    new_data_entry = data.copy()
                    new_data_entry['audio_filepath'] = str(new_audio_path_obj.resolve())
                    f_out.write(json.dumps(new_data_entry, ensure_ascii=False) + '\n')
                    total_samples += 1
                except Exception as e:
                    logger.error(f"Error procesando muestra original: {e}")
                    continue
            for line in tqdm(original_lines, desc="Augmentando"):
                try:
                    data = json.loads(line)
                    original_audio_path = Path(data['audio_filepath'])
                    if not original_audio_path.exists():
                        continue
                    y, sr = librosa.load(str(original_audio_path), sr=None, mono=True)
                    filename_prefix = original_audio_path.stem
                    augmented_samples = simple_augment_audio(y, sr, filename_prefix)
                    for aug_y, aug_sr, aug_name in augmented_samples:
                        new_audio_filename = f"{aug_name}.wav"
                        new_audio_path_obj = augmented_audio_dir / new_audio_filename
                        sf.write(str(new_audio_path_obj), aug_y, aug_sr)
                        new_data = data.copy()
                        new_data['name'] = aug_name
                        new_data['title'] = f"{data['title']} ({aug_name.split('_')[-1]})"
                        new_data['file_name'] = new_audio_filename
                        new_data['audio_filepath'] = str(new_audio_path_obj.resolve())
                        new_data['description'] = data['description']
                        f_out.write(json.dumps(new_data, ensure_ascii=False) + '\n')
                        total_samples += 1
                except Exception as e:
                    logger.error(f"Error procesando muestra: {e}")
                    continue
        return f"✅ Dataset augmentado: {total_samples} muestras en {output_path}"
    except Exception as e:
        return f"❌ Error en augmentación: {str(e)}"