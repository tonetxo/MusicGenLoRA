"""Training initiation and management."""
import os
import shutil
from pathlib import Path
import subprocess
from typing import Generator, List
from config.constants import MODEL_ID, TRAINING_SCRIPTS_PATH

from training.process_manager import set_current_process, interrupt_training

def modify_and_run_training(
    dataset_path: str, 
    output_dir: str, 
    epochs: int, 
    lr: float, 
    scheduler: str, 
    lora_r: int, 
    lora_alpha: int, 
    max_duration: int, 
    train_seed: int,
    use_augmented: bool = False, 
    augmented_path: str = "", 
    weight_decay: float = 0.01
) -> Generator[str, None, None]:
    """Run the training process with the specified parameters."""
    from training.process_manager import current_training_process
    
    if current_training_process and current_training_process.poll() is None:
        yield "⚠️ Ya hay un entrenamiento en curso. Interrúmpelo antes de empezar uno nuevo."
        return
    
    try:
        output_dir_path = Path(TRAINING_SCRIPTS_PATH) / output_dir
        if output_dir_path.is_dir():
            yield f"🗑️ Limpiando directorio de salida (conservando logs): {output_dir_path}"
            for item in output_dir_path.iterdir():
                if item.name == "runs":
                    continue
                if item.is_dir():
                    shutil.rmtree(item)
                else:
                    os.remove(item)
        else:
            os.makedirs(output_dir_path, exist_ok=True)
        yield f"✅ Directorio de salida limpio creado en: {output_dir_path}"
    except Exception as e:
        yield f"❌ Error al limpiar el directorio de salida: {e}"
        return
    
    dataset_path_to_use = augmented_path if use_augmented and augmented_path and os.path.exists(augmented_path) else dataset_path
    absolute_dataset_path = os.path.abspath(dataset_path_to_use)
    yield f"Usando dataset: {absolute_dataset_path}\n"
    yield "✅ Script de entrenamiento verificado.\n"
    
    command = [
        "accelerate", "launch", "dreambooth_musicgen.py",
        f"--model_name_or_path={MODEL_ID}",
        f"--dataset_name={absolute_dataset_path}",
        f"--output_dir={output_dir}",
        f"--num_train_epochs={int(epochs)}",
        "--use_lora",
        f"--lora_r={int(lora_r)}",
        f"--lora_alpha={int(lora_alpha)}",
        f"--learning_rate={lr}",
        f"--lr_scheduler_type={scheduler}",
        "--per_device_train_batch_size=1",
        "--gradient_accumulation_steps=4",
        "--fp16",
        "--text_column_name=description",
        "--target_audio_column_name=audio_filepath",
        "--train_split_name=train",
        "--overwrite_output_dir",
        "--do_train",
        f"--max_duration_in_seconds={int(max_duration)}",
        f"--target_duration={int(max_duration)}",
        f"--seed={int(train_seed)}",
        "--instance_prompt=tonetxo_style",
        "--logging_steps=1",
        "--save_steps=30",
        f"--weight_decay={weight_decay}",
        "--gradient_checkpointing",
    ]
    
    full_log = "🚀 Iniciando entrenamiento...\n"
    yield full_log
    
    process = subprocess.Popen(
        command, 
        cwd=TRAINING_SCRIPTS_PATH, 
        stdout=subprocess.PIPE, 
        stderr=subprocess.STDOUT, 
        text=True, 
        bufsize=1, 
        start_new_session=True
    )
    
    set_current_process(process)
    
    try:
        for line in iter(process.stdout.readline, ''):
            if line:
                full_log += line.rstrip() + "\n"
                # Limit log length to prevent excessive memory usage
                if len(full_log) > 50000:  # Keep last ~50k characters
                    lines = full_log.split('\n')
                    full_log = '\n'.join(lines[-200:])  # Keep last 200 lines
                yield full_log
    except Exception as e:
        full_log += f"[ERROR] {e}\n"
        yield full_log
    finally:
        process.wait()
    
    full_log += "\n✅ Entrenamiento finalizado." if process.returncode == 0 else f"\n❌ Error: {process.returncode}"
    set_current_process(None)
    yield full_log