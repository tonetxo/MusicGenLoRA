# -*- coding: utf-8 -*-
"""Refactored MusicGen DreamBooth application with modular architecture."""
import logging
from typing import Generator

import gradio as gr
import torch

from config.settings import load_settings, save_settings
from models.base_model import base_model
from models.lora_manager import switch_model_and_state
from prompts.prompt_manager import PromptManager
from prompts.ollama_manager import OllamaIntegration, OllamaPromptManager
from data.dataset_processor import chunk_dataset, augment_dataset_simple
from data.metadata_generator import generate_metadata, postprocess_descriptions
from training.trainer import modify_and_run_training
from training.process_manager import interrupt_training
from inference.generator import generate_music
from inference.audio_utils import save_generated_audio
from utils.common import free_gpu_memory

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Load settings
settings = load_settings()

# Initialize managers
prompt_manager = PromptManager()
ollama = OllamaIntegration()
ollama_prompt_manager = OllamaPromptManager()
available_ollama_models = ollama.get_available_models()
if not settings.get("ollama_model") and available_ollama_models:
    settings["ollama_model"] = available_ollama_models[0]

# Initial model state


# Helper functions
def update_prompt_dropdown(name, text):
    return prompt_manager.update_prompt(name, text), gr.Dropdown(choices=prompt_manager.get_prompt_names(), value=name)

def delete_prompt_dropdown(name):
    return prompt_manager.delete_prompt(name), gr.Dropdown(choices=prompt_manager.get_prompt_names())

def update_ollama_template_dropdown(name, template):
    return ollama_prompt_manager.update_prompt(name, template), gr.Dropdown(choices=ollama_prompt_manager.get_prompt_names(), value=name)

def delete_ollama_template_dropdown(name):
    return ollama_prompt_manager.delete_prompt(name), gr.Dropdown(choices=ollama_prompt_manager.get_prompt_names())


# Initial model state
initial_state = {"model": base_model, "lora_path": None}

def save_all_settings(*args):
    settings_dict = {
        "dataset_path": args[0], "output_dir": args[1], "epochs": args[2], "lr": args[3],
        "lr_scheduler": args[4], "weight_decay": args[5], "max_duration": args[6],
        "lora_r": args[7], "lora_alpha": args[8], "train_seed": args[9],
        "inference_prompt": args[10], "inference_duration": args[11], "inference_seed": args[12],
        "guidance_scale": args[13], "temperature": args[14], "top_k": args[15], 
        "top_p": args[16], "ollama_model": args[17]
    }
    save_settings(settings_dict)
    return "✅ Ajustes guardados"

from config.constants import TRAINING_DATA_PATH, AUGMENTED_DATA_PATH

# Main Gradio interface
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🎶 MusicGen DreamBooth – v4.8 (Parámetros Dinámicos)")
    
    active_model_state = gr.State(value=initial_state)
    continuous_generation_state = gr.State(value={'is_running': False})

    # Timer declared here (inside Blocks) - initially inactive
    timer = gr.Timer(10, active=False)

    with gr.Tabs():
        with gr.TabItem("🛠️ Entrenar LoRA"):
            save_settings_btn = gr.Button("💾 Guardar Todos los Ajustes")
            settings_save_output = gr.Textbox(label="Estado de los Ajustes", interactive=False)
            gr.Markdown("### 1. Preparación de Datos")
            prep_dataset_path_input = gr.Textbox(label="Ruta audios", value=settings.get("dataset_path", ""))
            with gr.Row():
                min_duration_metadata_slider = gr.Slider(label="Duración Mínima (s) para Metadata", minimum=1, maximum=30, value=5, step=1)
                max_duration_metadata_slider = gr.Slider(label="Duración Máxima (s) para Metadata", minimum=30, maximum=1200, value=60, step=10)
            generate_metadata_button = gr.Button("🤖 Generar metadata.jsonl")
            metadata_output = gr.Textbox(label="Resultado", lines=2)
            gr.Markdown("### Troceado de Dataset (para archivos largos)")
            chunked_output_path = gr.Textbox(label="Ruta salida troceado", value=TRAINING_DATA_PATH)
            chunk_duration_input = gr.Slider(label="Duración de troceado (s)", minimum=5, maximum=60, value=30, step=1)
            chunk_dataset_btn = gr.Button("✂️ Trocear Dataset")
            gr.Markdown("### Aumentación de Dataset")
            augmented_output_path = gr.Textbox(label="Ruta salida augmentado", value=AUGMENTED_DATA_PATH)
            use_augmented_cb = gr.Checkbox(label="Usar dataset augmentado", value=False)
            augment_dataset_btn = gr.Button("🔄 Augmentar Dataset")
            gr.Markdown("### Post-procesamiento de Descripciones")
            descriptions_dataset_path = gr.Textbox(label="Ruta dataset para mejorar descripciones", value=TRAINING_DATA_PATH)
            use_ollama_for_descriptions = gr.Checkbox(label="Usar Ollama para mejorar descripciones", value=True)
            postprocess_descriptions_btn = gr.Button("📝 Mejorar Descripciones", variant="secondary")
            gr.Markdown("### 2. Parámetros de Entrenamiento")
            output_dir_input = gr.Textbox(label="Carpeta LoRA", value=settings.get("output_dir", ""))
            epochs_input = gr.Slider(label="Épocas", minimum=1, maximum=100, step=1, value=settings.get("epochs", 15))
            lr_input = gr.Number(label="LR", value=settings.get("lr", 0.0001), precision=6, step=0.00001)
            scheduler_input = gr.Dropdown(label="LR Scheduler", choices=["linear", "cosine", "constant"], value=settings.get("lr_scheduler", "linear"))
            weight_decay_input = gr.Slider(label="Weight Decay", minimum=0.0, maximum=0.2, step=0.01, value=settings.get("weight_decay", 0.01))
            max_duration_input = gr.Slider(label="Duración (s)", minimum=5, maximum=40, value=settings.get("max_duration", 8), step=1)
            r_input = gr.Slider(label="R", minimum=4, maximum=128, step=4, value=settings.get("lora_r", 8))
            alpha_input = gr.Slider(label="Alpha", minimum=4, maximum=256, step=4, value=settings.get("lora_alpha", 16))
            train_seed_input = gr.Number(label="Semilla", value=settings.get("train_seed", 42))
            gr.Markdown("### 3. Iniciar")
            launch_train_btn = gr.Button("🚀 Entrenar", variant="primary")
            interrupt_train_btn = gr.Button("🛑 Interrumpir")
            # Training log with custom CSS class for auto-scrolling
            train_log = gr.Textbox(label="Log", lines=15, interactive=False)

        with gr.TabItem("✍️ Gestor de Prompts"):
            with gr.Row():
                with gr.Column(scale=2):
                    prompt_select_dd = gr.Dropdown(label="Prompts guardados", choices=prompt_manager.get_prompt_names())
                    prompt_name_tb = gr.Textbox(label="Nombre del Prompt")
                    save_prompt_btn = gr.Button("💾 Guardar")
                    delete_prompt_btn = gr.Button("🗑️ Eliminar")
                    prompt_status_tb = gr.Textbox(label="Estado", interactive=False)
                    prompt_text_area = gr.Textbox(label="Texto del Prompt", lines=5)
                with gr.Column(scale=1):
                    # Ollama Prompt Template Management
                    gr.Markdown("### 🤖 Plantillas Ollama")
                    ollama_template_select = gr.Dropdown(label="Plantillas Ollama", choices=ollama_prompt_manager.get_prompt_names())
                    ollama_template_name = gr.Textbox(label="Nombre Plantilla")
                    ollama_template_content = gr.Textbox(label="Contenido Plantilla", lines=4, placeholder="Use {prompt} como marcador para el prompt del usuario")
                    save_ollama_template_btn = gr.Button("💾 Guardar Plantilla")
                    delete_ollama_template_btn = gr.Button("🗑️ Eliminar Plantilla")

            
            ollama_model_dd = gr.Dropdown(label="Modelo Ollama", choices=available_ollama_models, value=settings.get("ollama_model", ""))
            unload_ollama_btn = gr.Button("🗑️ Descargar modelo")
            free_gpu_btn = gr.Button("🧹 Liberar Memoria GPU")

            enhance_btn = gr.Button("🔧 Mejorar con Ollama", variant="primary")


        with gr.TabItem("🎵 Generador"):
            with gr.Row():
                prompt_input = gr.Textbox(label="Prompt", value=settings.get("inference_prompt", "tonetxo_style, synthwave"), show_copy_button=True)
                lora_path_input = gr.File(label="Arrastra LoRA", file_count="multiple")
            with gr.Row():
                inference_seed_input = gr.Number(label="Semilla", value=settings.get("inference_seed", -1))
                duration_slider = gr.Slider(label="Duración (s)", minimum=5, maximum=40, value=settings.get("inference_duration", 8), step=1)
            with gr.Row():
                generate_btn = gr.Button("🎹 Generar", variant="primary")
                continuous_generate_btn = gr.Button("🔄 Generación Continua", variant="secondary")
                stop_generate_btn = gr.Button("🛑 Detener", variant="stop")
            
            # Interval field added here
            interval_input = gr.Number(label="Intervalo entre generaciones (segundos)", value=10, minimum=1, step=1)

            status_output = gr.Textbox(label="Estado", value="✅ Modelo Base")
            with gr.Accordion("🎛️ Parámetros de Generación (Modificables en tiempo real)", open=True):
                with gr.Row():
                    guidance_slider = gr.Slider(label="CFG Scale", minimum=1, maximum=20, value=settings.get("guidance_scale", 3.0), step=0.1)
                    temperature_slider = gr.Slider(label="Temperature", minimum=0.1, maximum=2.0, value=settings.get("temperature", 1.0), step=0.1)
                with gr.Row():
                    topk_slider = gr.Slider(label="Top-k", minimum=0, maximum=500, value=settings.get("top_k", 250), step=1)
                    topp_slider = gr.Slider(label="Top-p", minimum=0.0, maximum=1.0, value=settings.get("top_p", 0.0), step=0.01)
            audio_out = gr.Audio(label="Audio Generado", type="numpy")
            with gr.Row():
                save_audio_btn = gr.Button("💾 Guardar Audio")
                save_output = gr.Textbox(label="Estado Guardado", interactive=False)

    # --- Eventos ---
    all_settings_comps = [
        prep_dataset_path_input, output_dir_input, epochs_input, lr_input, scheduler_input, 
        weight_decay_input, max_duration_input, r_input, alpha_input, train_seed_input,
        prompt_input, duration_slider, inference_seed_input, guidance_slider, 
        temperature_slider, topk_slider, topp_slider, ollama_model_dd
    ]
    save_settings_btn.click(save_all_settings,
        inputs=all_settings_comps,
        outputs=settings_save_output
    )
    
    generate_metadata_button.click(
        generate_metadata, 
        inputs=[prep_dataset_path_input, min_duration_metadata_slider, max_duration_metadata_slider], 
        outputs=metadata_output
    )
    
    chunk_dataset_btn.click(
        chunk_dataset, 
        inputs=[prep_dataset_path_input, chunked_output_path, chunk_duration_input], 
        outputs=metadata_output
    )
    
    augment_dataset_btn.click(
        augment_dataset_simple, 
        inputs=[prep_dataset_path_input, augmented_output_path], 
        outputs=metadata_output
    )
    
    postprocess_descriptions_btn.click(
        lambda path, use_o, model: postprocess_descriptions(path, use_o, model, ollama), 
        inputs=[descriptions_dataset_path, use_ollama_for_descriptions, ollama_model_dd], 
        outputs=metadata_output
    )
    
    launch_train_btn.click(
        modify_and_run_training,
        inputs=[
            prep_dataset_path_input, output_dir_input, epochs_input, lr_input, scheduler_input, 
            r_input, alpha_input, max_duration_input, train_seed_input, use_augmented_cb, 
            augmented_output_path, weight_decay_input
        ],
        outputs=train_log
    )
    
    interrupt_train_btn.click(interrupt_training, outputs=train_log)
    
    prompt_select_dd.change(
        lambda name: prompt_manager.get_prompt_text(name), 
        inputs=prompt_select_dd, 
        outputs=prompt_text_area
    )
    
    save_prompt_btn.click(update_prompt_dropdown, 
        inputs=[prompt_name_tb, prompt_text_area], 
        outputs=[prompt_status_tb, prompt_select_dd]
    )
    
    delete_prompt_btn.click(delete_prompt_dropdown, 
        inputs=prompt_name_tb, 
        outputs=[prompt_status_tb, prompt_select_dd]
    )
    
    
    
    # Enhanced version that uses selected Ollama template
    enhance_btn.click(
        lambda model, prompt, template_name: 
            ollama.enhance_and_translate_prompt(
                model, prompt,
                ollama_prompt_manager.get_prompt_template(template_name) if template_name else None
            ),
        inputs=[ollama_model_dd, prompt_text_area, ollama_template_select],
        outputs=prompt_text_area
    )
    
    unload_ollama_btn.click(ollama.unload_ollama_model, inputs=[ollama_model_dd], outputs=prompt_status_tb)
    free_gpu_btn.click(
        lambda state: "❌ Modelo no disponible. Reinicia la aplicación." if state.get('model') is None else free_gpu_memory(state['model']),
        inputs=[active_model_state],
        outputs=prompt_status_tb
    )

    lora_path_input.change(switch_model_and_state, inputs=[lora_path_input, active_model_state], outputs=[active_model_state, status_output])
    
    # --- Eventos para Plantillas Ollama ---
    ollama_template_select.change(
        lambda name: ollama_prompt_manager.get_prompt_template(name), 
        inputs=ollama_template_select, 
        outputs=ollama_template_content
    )
    
    save_ollama_template_btn.click(update_ollama_template_dropdown, 
        inputs=[ollama_template_name, ollama_template_content], 
        outputs=[prompt_status_tb, ollama_template_select]
    )
    
    delete_ollama_template_btn.click(delete_ollama_template_dropdown, 
        inputs=ollama_template_name, 
        outputs=[prompt_status_tb, ollama_template_select]
    )
    


    # --- Eventos de Generación ---
    # Generación única
    generate_btn.click(
        switch_model_and_state,
        inputs=[lora_path_input, active_model_state],
        outputs=[active_model_state, status_output]
    ).then(
        lambda state, prompt, duration, seed, guidance, temp, topk, topp: generate_music(
            state['model'], prompt, duration, seed, guidance, temp, topk, topp
        ),
        inputs=[active_model_state, prompt_input, duration_slider, inference_seed_input, guidance_slider, temperature_slider, topk_slider, topp_slider],
        outputs=[status_output, audio_out]
    ).then(
        lambda audio_data: save_generated_audio(audio_data) if audio_data else "❌ No hay audio para guardar",
        inputs=[audio_out],
        outputs=[save_output]
    )

    # === NUEVO: GENERACIÓN CONTINUA CON TIMER ===
    def start_continuous_timer(state):
        state["is_running"] = True
        return state, gr.Timer(active=True), "🔄 Generación continua iniciada..."

    def stop_continuous_timer(state):
        state["is_running"] = False
        return state, gr.Timer(active=False), "🛑 Generación continua detenida"

    def timer_step(
        continuous_state,
        model_state,
        lora_files,
        prompt,
        duration,
        seed,
        guidance,
        temp,
        topk,
        topp,
    ):
        if model_state.get('model') is None:
            return continuous_state, model_state, "❌ Modelo no disponible. Reinicia la aplicación.", None
        if not continuous_state.get("is_running", False):
            return continuous_state, model_state, "⏹️ Pausado", None

        try:
            # 1. Switch model state first
            new_model_state, switch_status = switch_model_and_state(lora_files, model_state)
            
            # 2. Generate music with the updated model
            status, audio = generate_music(
                new_model_state['model'], prompt, duration, seed, guidance, temp, topk, topp
            )
            
            if audio is not None:
                save_result = save_generated_audio(audio)
                status = f"🔄 {switch_status.replace('✅', '').strip()} | {save_result}"
            
            return continuous_state, new_model_state, status, audio
        
        except Exception as e:
            logger.error(f"Error en generación continua: {e}")
            # Try to recover by resetting to base model
            new_model_state, _ = switch_model_and_state([], model_state)
            return continuous_state, new_model_state, f"❌ Error: {str(e)}", None

    # Update timer when interval changes
    interval_input.change(
        lambda x: gr.Timer(active=False) if x <= 0 else gr.Timer(value=x, active=False),
        inputs=interval_input,
        outputs=timer
    )

    continuous_generate_btn.click(
        start_continuous_timer,
        inputs=[continuous_generation_state],
        outputs=[continuous_generation_state, timer, status_output]
    )

    stop_generate_btn.click(
        stop_continuous_timer,
        inputs=[continuous_generation_state],
        outputs=[continuous_generation_state, timer, status_output]
    )

    timer.tick(
        timer_step,
        inputs=[
            continuous_generation_state,
            active_model_state,
            lora_path_input,
            prompt_input,
            duration_slider,
            inference_seed_input,
            guidance_slider,
            temperature_slider,
            topk_slider,
            topp_slider,
        ],
        outputs=[
            continuous_generation_state,
            active_model_state,
            status_output,
            audio_out,
        ]
    )

    save_audio_btn.click(
        save_generated_audio,
        inputs=[audio_out],
        outputs=[save_output]
    )

if __name__ == "__main__":
    demo.launch()