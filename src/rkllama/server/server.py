# Import libs
import sys, os, subprocess, resource, argparse, shutil, time, requests, json, datetime, logging, threading, psutil
import re
from dotenv import load_dotenv
from huggingface_hub import hf_hub_url, HfFileSystem
from flask import Flask, request, jsonify, Response, stream_with_context, send_file
from flask_cors import CORS
from pathlib import Path
import random

# Local file
from rkllama.api.classes import *
from rkllama.api.rkllm import *
from rkllama.api.process import Request
import rkllama.api.variables as variables
from rkllama.api.debug_utils import check_response_format
from rkllama.api.format_utils import strtobool, openai_to_ollama_chat_request, openai_to_ollama_generate_request, ollama_to_openai_chat, openai_to_ollama_response, OpenAIToOllamaStreamConverter
from rkllama.api.model_utils import (
    extract_model_details, 
    get_huggingface_model_info,
    get_model_modalities,
    get_property_modelfile, get_model_full_options, find_rkllm_model_name, is_rkllm_model, is_gguf_model, get_gguf_model_path
)
from rkllama.api.worker import WorkerManager
from rkllama.api.server_utils import EndpointHandler
from rkllama.api.upload_utils import (
    UploadError,
    cancel_upload_session,
    complete_upload_session,
    get_upload_session,
    init_upload_session,
    list_upload_sessions,
    write_upload_chunk,
)

# Import the config module
import rkllama.config

# Check for debug mode using the improved method
DEBUG_MODE = rkllama.config.is_debug_mode()

# Ensure logs directory exists before configuring logging
logs_dir = rkllama.config.get_path("logs")
os.makedirs(logs_dir, exist_ok=True)

# Set up logging with appropriate level based on debug mode
logging_level = logging.DEBUG if DEBUG_MODE else logging.INFO
logging.basicConfig(
    level=logging_level,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(logs_dir, "rkllama_server.log"))
    ]
)
logger = logging.getLogger("rkllama.server")

def print_color(message, color):
    # Function for displaying color messages
    colors = {
        "red": "\033[91m",
        "green": "\033[92m",
        "yellow": "\033[93m",
        "blue": "\033[94m",
        "magenta": "\033[95m",
        "cyan": "\033[96m",
        "reset": "\033[0m"
    }
    print(f"{colors.get(color, colors['reset'])}{message}{colors['reset']}")


# loaded_models = [] # Global variable to store the models loaded into memory
variables.worker_manager_rkllm = WorkerManager()


def _escape_modelfile_value(value):
    if value is None:
        return ""
    return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\r", "").replace("\n", "\\n")


def create_modelfile(huggingface_path="", From="", system="", model_name=None, overrides=None):
    opts = dict(overrides or {})

    def _opt(key, config_key):
        val = opts.get(key)
        if val is not None and str(val).strip() != "":
            return val
        return rkllama.config.get("model", config_key)

    lines = [
        "",
        f'FROM="{_escape_modelfile_value(From)}"',
        "",
        f'HUGGINGFACE_PATH="{_escape_modelfile_value(huggingface_path)}"',
        "",
        f'SYSTEM="{_escape_modelfile_value(system)}"',
        "",
        f'TEMPERATURE={_opt("temperature", "default_temperature")}',
        "",
        f'ENABLE_THINKING={_opt("enable_thinking", "default_enable_thinking")}',
        "",
        f'NUM_CTX={_opt("num_ctx", "default_num_ctx")}',
        "",
        f'MAX_NEW_TOKENS={_opt("max_new_tokens", "default_max_new_tokens")}',
        "",
        f'TOP_K={_opt("top_k", "default_top_k")}',
        "",
        f'TOP_P={_opt("top_p", "default_top_p")}',
        "",
        f'REPEAT_PENALTY={_opt("repeat_penalty", "default_repeat_penalty")}',
        "",
        f'FREQUENCY_PENALTY={_opt("frequency_penalty", "default_frequency_penalty")}',
        "",
        f'PRESENCE_PENALTY={_opt("presence_penalty", "default_presence_penalty")}',
        "",
        f'MIROSTAT={_opt("mirostat", "default_mirostat")}',
        "",
        f'MIROSTAT_TAU={_opt("mirostat_tau", "default_mirostat_tau")}',
        "",
        f'MIROSTAT_ETA={_opt("mirostat_eta", "default_mirostat_eta")}',
    ]

    # Optional native template & multimodal vision/audio parameters
    optional_string_keys = [
        ("system_prompt", "SYSTEM_PROMPT"),
        ("prompt_prefix", "PROMPT_PREFIX"),
        ("prompt_postfix", "PROMPT_POSTFIX"),
        ("img_start", "IMG_START"),
        ("img_end", "IMG_END"),
        ("img_content", "IMG_CONTENT"),
        ("audio_start", "AUDIO_START"),
        ("audio_end", "AUDIO_END"),
        ("audio_content", "AUDIO_CONTENT"),
        ("vision_encoder", "VISION_ENCODER"),
        ("audio_encoder", "AUDIO_ENCODER"),
    ]
    optional_scalar_keys = [
        ("image_width", "IMAGE_WIDTH"),
        ("image_height", "IMAGE_HEIGHT"),
        ("n_image_tokens", "N_IMAGE_TOKENS"),
        ("enable_prompt_cache", "ENABLE_PROMPT_CACHE"),
    ]
    for opt_key, mf_key in optional_string_keys:
        val = opts.get(opt_key)
        if val is not None and str(val) != "":
            lines.extend(["", f'{mf_key}="{_escape_modelfile_value(val)}"'])
    for opt_key, mf_key in optional_scalar_keys:
        val = opts.get(opt_key)
        if val is not None and str(val).strip() != "":
            lines.extend(["", f"{mf_key}={val}"])

    lines.extend(["", ""])
    struct_modelfile = "\n".join(lines)

    # Use config for models path
    path = os.path.join(rkllama.config.get_path("models"), model_name)

    # Create the directory if it doesn't exist
    if not os.path.exists(path):
        os.makedirs(path)

    # Create the Modelfile and write the content
    with open(os.path.join(path, "Modelfile"), "w", encoding="utf-8") as f:
        f.write(struct_modelfile)


def load_model(model_name, huggingface_path=None, system="", From=None, request_options=None, loaded_by=None):

    # Auto-detect caller from request headers if not explicitly provided
    if loaded_by is None:
        try:
            from flask import request as flask_request
            loaded_by = flask_request.headers.get("X-Loaded-By") or flask_request.headers.get("User-Agent", "unknown")
        except RuntimeError:
            loaded_by = "internal"

    # Use config for models path
    model_dir = os.path.join(rkllama.config.get_path("models"), model_name)
    
    if not os.path.exists(model_dir):
        return None, f"Model directory '{model_name}' not found."
    
    # Check if model is RKLLM to download tokenizer (if not locally exists already)
    model_path = None
    if is_rkllm_model(model_name):
        if not os.path.exists(os.path.join(model_dir, "Modelfile")) and (huggingface_path is None and From is None):
            return None, f"Modelfile not found in '{model_name}' directory."
        elif huggingface_path is not None and From is not None:
            create_modelfile(huggingface_path=huggingface_path, From=From, system=system, model_name=model_name)
            time.sleep(0.1)
        
        # Load modelfile
        load_dotenv(os.path.join(model_dir, "Modelfile"), override=True)
        
        from_value = os.getenv("FROM")
        huggingface_path = (os.getenv("HUGGINGFACE_PATH") or "").strip()
        
        # View config Vars
        print_color(f"FROM: {from_value}\nHuggingFace Path: {huggingface_path or '(none - local/embedded tokenizer)'}", "green")
        
        if not from_value:
            return None, "FROM not defined in Modelfile."

        # Change value of model_id with huggingface_path (or model_name if offline/embedded)
        variables.model_id = huggingface_path or model_name

        # Construct the rkllm model path
        model_path = os.path.join(model_dir, from_value)
        if not os.path.isfile(model_path):
            return None, f"Model weight file '{from_value}' not found in '{model_name}' directory."

    elif is_gguf_model(model_name):
        # Construct the GGUF  model path
        model_path = get_gguf_model_path(model_name)

    # Merge model parameters from Modelfile with any request overrides
    request_options = get_model_full_options(model_name, rkllama.config.get_path("models"), request_options)

    # Model loaded into memory
    model_loaded = variables.worker_manager_rkllm.add_worker(model_name, model_path, model_dir, options=request_options, loaded_by=loaded_by)

    if not model_loaded:
        return None, f"Unexpected Error loading the model {model_name} into memory. Check the file .rkllm is not corrupted, properties in Modelfile (like Context Length allowed by the model) and resources available in the server"
    else:
        return None, None

def unload_model(model_name):
    # Relese the model from memory
    variables.worker_manager_rkllm.stop_worker(model_name)


app = Flask(__name__)
# Enable CORS for all routes
CORS(app)

# Original RKLLAMA Routes:
# GET    /models
# POST   /load_model
# POST   /unload_model
# POST   /generate
# POST   /pull
# DELETE /rm

# Route to view models
@app.route('/models', methods=['GET'])
def list_models():
    # Return the list of available models using config path
    models_dir = rkllama.config.get_path("models")
    
    if not os.path.exists(models_dir):
        return jsonify({"error": f"The models directory {models_dir} is not found."}), 500

    direct_models = [f for f in os.listdir(models_dir) if f.endswith(".rkllm") or f.endswith(".gguf")]

    for model in direct_models:
        model_name = os.path.splitext(model)[0]
        model_dir = os.path.join(models_dir, model_name)
        
        os.makedirs(model_dir, exist_ok=True)
        
        shutil.move(os.path.join(models_dir, model), os.path.join(model_dir, model))
    
    model_dirs = []
    for subdir in os.listdir(models_dir):
        if subdir.startswith("."):
            continue
        subdir_path = os.path.join(models_dir, subdir)
        if os.path.isdir(subdir_path):
            for file in os.listdir(subdir_path):
                if file.endswith(".rkllm") or file.endswith(".gguf"):
                    model_dirs.append(subdir)
                    break

    return jsonify({"models": model_dirs}), 200

# Delete a model
@app.route('/rm', methods=['DELETE'])
def rm_model():
    data = request.get_json(force=True)
    if "model" not in data:
        return jsonify({"error": "Please specify a model."}), 400

    model_name = data['model']

    model_path = os.path.join(rkllama.config.get_path("models"), model_name)
    if not os.path.exists(model_path):
        return jsonify({"error": f"Model directory for '{model_name}' not found"}), 404

    # Check if model is currently loaded
    if variables.worker_manager_rkllm.exists_model_loaded(model_name):   
        if DEBUG_MODE:
            logger.debug(f"Unloading model '{model_name}' before deletion")
        unload_model(model_name)

    # Cancel any active download for this model before deleting
    with variables.downloads_lock:
        cancel_entry = variables.download_cancel_events.get(model_name)
        if cancel_entry:
            cancel_entry["action"] = "cancel"
            cancel_entry["event"].set()
        variables.active_downloads.pop(model_name, None)

    try:
        if DEBUG_MODE:
            logger.debug(f"Deleting model directory: {model_path}")
        shutil.rmtree(model_path)
        EndpointHandler.invalidate_tokenizer_cache(model_name)
        
        return jsonify({"message": f"The model has been successfully deleted!"}), 200
    except Exception as e:
        logger.error(f"Failed to delete model '{model_name}': {str(e)}")
        return jsonify({"error": f"Failed to delete model: {str(e)}"}), 500

    # os.remove(model_path)


def _part_paths(local_filename):
    return f"{local_filename}.part", f"{local_filename}.part.json"


def _remove_file_quietly(path):
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass


def _read_part_metadata(meta_filename):
    if not os.path.exists(meta_filename):
        return None
    try:
        with open(meta_filename, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else None
    except Exception:
        return None


def _write_part_metadata(meta_filename, metadata):
    tmp_path = f"{meta_filename}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f)
        os.replace(tmp_path, meta_filename)
    except Exception as e:
        logger.debug(f"Could not write download metadata {meta_filename}: {e}")
        _remove_file_quietly(tmp_path)


def _parse_content_range(header_value):
    """Parse HTTP Content-Range header like 'bytes 100-199/200' -> (start, end, total|None)."""
    if not header_value:
        return None
    match = re.match(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", header_value.strip(), re.IGNORECASE)
    if not match:
        return None
    start = int(match.group(1))
    end = int(match.group(2))
    total = None if match.group(3) == "*" else int(match.group(3))
    return start, end, total


def _cleanup_empty_model_dir(model_dir):
    """Remove model_dir if it contains no completed model weights or other partial downloads."""
    if not os.path.isdir(model_dir):
        return
    try:
        entries = os.listdir(model_dir)
        has_model_assets = any(
            name.endswith((".rkllm", ".gguf", ".rknn", ".part", ".part.json"))
            for name in entries
        )
        if not has_model_assets:
            shutil.rmtree(model_dir, ignore_errors=True)
    except OSError:
        pass


def _get_valid_partial_size(part_filename, meta_filename, repo, file, total_size, blob_id=None):
    """Return valid resumable byte offset on disk, cleaning up stale/corrupt .part files."""
    if not os.path.exists(part_filename):
        return 0, None

    try:
        part_size = os.path.getsize(part_filename)
    except OSError:
        return 0, None

    meta = _read_part_metadata(meta_filename)
    is_stale = False

    if part_size < 0 or (total_size > 0 and part_size > total_size):
        is_stale = True
    elif meta is not None:
        if meta.get("repo") not in (None, repo):
            is_stale = True
        elif meta.get("file") not in (None, file):
            is_stale = True
        elif total_size > 0 and meta.get("total_bytes") not in (None, total_size):
            is_stale = True
        elif blob_id and meta.get("blob_id") and meta.get("blob_id") != blob_id:
            is_stale = True

    if is_stale:
        logger.info(f"Discarding stale partial download at {part_filename}")
        _remove_file_quietly(part_filename)
        _remove_file_quietly(meta_filename)
        return 0, None

    return part_size, meta


def _discover_resumable_downloads():
    """Scan models directory for unfinished .part.json downloads (e.g. after server restart)."""
    models_dir = rkllama.config.get_path("models")
    if not os.path.isdir(models_dir):
        return

    try:
        subdirs = os.listdir(models_dir)
    except OSError:
        return

    for entry in subdirs:
        if entry.startswith("."):
            continue
        subdir_path = os.path.join(models_dir, entry)
        if not os.path.isdir(subdir_path):
            continue

        try:
            files = os.listdir(subdir_path)
        except OSError:
            continue

        for fname in files:
            if not fname.endswith(".part.json"):
                continue

            meta_path = os.path.join(subdir_path, fname)
            part_path = meta_path[:-5]  # strip '.json' -> '...part'
            meta = _read_part_metadata(meta_path)
            if not meta:
                continue

            model_name = meta.get("model_name") or entry
            repo = meta.get("repo")
            remote_file = meta.get("file")
            total_bytes = int(meta.get("total_bytes") or 0)

            with variables.downloads_lock:
                existing = variables.active_downloads.get(model_name)
                if existing and existing.get("status") == "downloading":
                    continue

                if not os.path.exists(part_path):
                    if not existing:
                        _remove_file_quietly(meta_path)
                    continue

                try:
                    part_size = os.path.getsize(part_path)
                except OSError:
                    continue

                if existing:
                    continue

                saved_status = meta.get("status", "paused")
                error_msg = meta.get("error")
                if saved_status == "downloading":
                    saved_status = "paused"
                    error_msg = "Download interrupted (server restarted)"

                progress = int((part_size / total_bytes) * 100) if total_bytes > 0 else 0
                variables.active_downloads[model_name] = {
                    "status": saved_status,
                    "progress": min(100, progress),
                    "downloaded_bytes": part_size,
                    "total_bytes": total_bytes,
                    "resumed_from_bytes": part_size,
                    "resumable": bool(repo and remote_file),
                    "repo": repo,
                    "file": remote_file,
                    "error": error_msg,
                }


def download_thread_func(repo, file, model_name, local_filename, total_size, blob_id=None, cancel_entry=None):
    part_filename, meta_filename = _part_paths(local_filename)
    model_dir = os.path.dirname(local_filename)

    if cancel_entry is None:
        cancel_entry = {"event": threading.Event(), "action": None}
        with variables.downloads_lock:
            variables.download_cancel_events[model_name] = cancel_entry

    def build_meta(status, etag=None, error=None):
        return {
            "repo": repo,
            "file": file,
            "model_name": model_name,
            "local_file": os.path.basename(local_filename),
            "total_bytes": total_size,
            "blob_id": blob_id,
            "etag": etag,
            "status": status,
            "error": error,
        }

    saved_etag = None
    resumed_from = 0

    try:
        existing_size, existing_meta = _get_valid_partial_size(
            part_filename, meta_filename, repo, file, total_size, blob_id=blob_id
        )
        saved_etag = existing_meta.get("etag") if existing_meta else None

        # If partial file already has all bytes, finalize immediately
        if total_size > 0 and existing_size == total_size:
            os.replace(part_filename, local_filename)
            _remove_file_quietly(meta_filename)
            variables.active_downloads[model_name] = {
                "status": "completed",
                "progress": 100,
                "downloaded_bytes": total_size,
                "total_bytes": total_size,
                "resumed_from_bytes": existing_size,
                "resumable": False,
                "repo": repo,
                "file": file,
                "error": None,
            }
            logger.info(f"Model {model_name} finalized from existing partial file.")
            return

        url = hf_hub_url(repo_id=repo, filename=file)
        chunk_size = 65536  # 64KB

        for attempt in range(2):
            headers = {}
            if existing_size > 0:
                headers["Range"] = f"bytes={existing_size}-"

            with requests.get(url, headers=headers, stream=True, timeout=(15, 60)) as r:
                # Handle Range Not Satisfiable (416) by restarting cleanly from byte 0
                if existing_size > 0 and r.status_code == 416 and attempt == 0:
                    logger.warning(
                        f"Range request returned 416 for {model_name} at offset {existing_size}; restarting from byte 0."
                    )
                    _remove_file_quietly(part_filename)
                    _remove_file_quietly(meta_filename)
                    existing_size = 0
                    saved_etag = None
                    continue

                r.raise_for_status()

                resp_etag = r.headers.get("ETag") or r.headers.get("X-Linked-ETag")

                if existing_size > 0 and r.status_code == 206:
                    content_range = _parse_content_range(r.headers.get("Content-Range"))
                    range_mismatch = (
                        content_range is not None
                        and (
                            content_range[0] != existing_size
                            or (content_range[2] is not None and content_range[2] != total_size)
                        )
                    )
                    etag_mismatch = bool(saved_etag and resp_etag and saved_etag != resp_etag)

                    if (range_mismatch or etag_mismatch) and attempt == 0:
                        logger.warning(
                            f"Remote file changed or Content-Range mismatch for {model_name}; restarting from byte 0."
                        )
                        _remove_file_quietly(part_filename)
                        _remove_file_quietly(meta_filename)
                        existing_size = 0
                        saved_etag = None
                        continue

                    file_mode = "ab"
                    downloaded_size = existing_size
                    resumed_from = existing_size
                    logger.info(
                        f"Resuming download of {model_name} from byte {existing_size} / {total_size}"
                    )
                else:
                    if existing_size > 0:
                        logger.info(
                            f"Server did not honor Range request (HTTP {r.status_code}) for {model_name}; restarting from byte 0."
                        )
                    file_mode = "wb"
                    downloaded_size = 0
                    resumed_from = 0

                active_etag = resp_etag or saved_etag
                saved_etag = active_etag
                _write_part_metadata(meta_filename, build_meta("downloading", etag=active_etag))

                initial_progress = min(100, int((downloaded_size / total_size) * 100)) if total_size > 0 else 0
                variables.active_downloads[model_name] = {
                    "status": "downloading",
                    "progress": initial_progress,
                    "downloaded_bytes": downloaded_size,
                    "total_bytes": total_size,
                    "resumed_from_bytes": resumed_from,
                    "resumable": False,
                    "repo": repo,
                    "file": file,
                    "error": None,
                }

                stopped_early = False
                with open(part_filename, file_mode) as f:
                    for chunk in r.iter_content(chunk_size=chunk_size):
                        if cancel_entry["event"].is_set():
                            stopped_early = True
                            break
                        if chunk:
                            f.write(chunk)
                            downloaded_size += len(chunk)
                            progress = min(100, int((downloaded_size / total_size) * 100)) if total_size > 0 else 0
                            variables.active_downloads[model_name] = {
                                "status": "downloading",
                                "progress": progress,
                                "downloaded_bytes": downloaded_size,
                                "total_bytes": total_size,
                                "resumed_from_bytes": resumed_from,
                                "resumable": False,
                                "repo": repo,
                                "file": file,
                                "error": None,
                            }

                if stopped_early or cancel_entry["event"].is_set():
                    action = cancel_entry.get("action") or "pause"
                    if action == "cancel":
                        _remove_file_quietly(part_filename)
                        _remove_file_quietly(meta_filename)
                        _cleanup_empty_model_dir(model_dir)
                        with variables.downloads_lock:
                            variables.active_downloads.pop(model_name, None)
                        logger.info(f"Download cancelled for model {model_name}.")
                        return

                    disk_size = os.path.getsize(part_filename) if os.path.exists(part_filename) else downloaded_size
                    progress = min(100, int((disk_size / total_size) * 100)) if total_size > 0 else 0
                    _write_part_metadata(meta_filename, build_meta("paused", etag=active_etag))
                    variables.active_downloads[model_name] = {
                        "status": "paused",
                        "progress": progress,
                        "downloaded_bytes": disk_size,
                        "total_bytes": total_size,
                        "resumed_from_bytes": disk_size,
                        "resumable": True,
                        "repo": repo,
                        "file": file,
                        "error": None,
                    }
                    logger.info(
                        f"Download paused for model {model_name} at {disk_size} / {total_size} bytes ({progress}%)."
                    )
                    return

                # Verify full payload was written before promoting .part -> final file
                disk_size = os.path.getsize(part_filename) if os.path.exists(part_filename) else 0
                if total_size > 0 and disk_size != total_size:
                    raise IOError(
                        f"Incomplete download: received {disk_size} of {total_size} bytes"
                    )

                os.replace(part_filename, local_filename)
                _remove_file_quietly(meta_filename)

                variables.active_downloads[model_name] = {
                    "status": "completed",
                    "progress": 100,
                    "downloaded_bytes": total_size,
                    "total_bytes": total_size,
                    "resumed_from_bytes": resumed_from,
                    "resumable": False,
                    "repo": repo,
                    "file": file,
                    "error": None,
                }
                logger.info(f"Model {model_name} downloaded successfully.")
                return

    except Exception as download_error:
        # Preserve .part file on error so the download can be resumed later
        if cancel_entry["event"].is_set() and cancel_entry.get("action") == "cancel":
            _remove_file_quietly(part_filename)
            _remove_file_quietly(meta_filename)
            _cleanup_empty_model_dir(model_dir)
            with variables.downloads_lock:
                variables.active_downloads.pop(model_name, None)
            logger.info(f"Download cancelled for model {model_name}.")
            return

        disk_size = os.path.getsize(part_filename) if os.path.exists(part_filename) else 0
        progress = min(100, int((disk_size / total_size) * 100)) if total_size > 0 else 0
        _write_part_metadata(
            meta_filename,
            build_meta("failed", etag=saved_etag, error=str(download_error)),
        )
        variables.active_downloads[model_name] = {
            "status": "failed",
            "progress": progress,
            "downloaded_bytes": disk_size,
            "total_bytes": total_size,
            "resumed_from_bytes": disk_size,
            "resumable": True,
            "repo": repo,
            "file": file,
            "error": str(download_error),
        }
        logger.error(
            f"Error downloading model {model_name} (saved {disk_size}/{total_size} bytes for resume): {str(download_error)}"
        )
    finally:
        with variables.downloads_lock:
            if variables.download_cancel_events.get(model_name) is cancel_entry:
                variables.download_cancel_events.pop(model_name, None)


def _start_or_resume_download(repo, file, model_name):
    """Prepare directories/metadata and start (or resume) a background model download.

    Returns a tuple: (state, message_or_error, status_dict)
    where state is one of: 'started', 'resumed', 'already_downloading', 'already_completed', 'error'.
    """
    local_basename = os.path.basename(file)
    model_dir = os.path.join(rkllama.config.get_path("models"), model_name)
    local_filename = os.path.join(model_dir, local_basename)
    part_filename, meta_filename = _part_paths(local_filename)

    with variables.downloads_lock:
        existing = variables.active_downloads.get(model_name)
        if existing and existing.get("status") == "downloading":
            return (
                "already_downloading",
                f"Downloading {file} ({existing['total_bytes'] / (1024**2):.2f} MB) is already running in background...",
                existing,
            )

    # Fetch remote file metadata from Hugging Face
    fs = HfFileSystem()
    file_info = fs.info(repo + "/" + file)
    total_size = int(file_info.get("size") or 0)
    if total_size <= 0:
        return ("error", "Error: Unable to retrieve file size.", None)

    blob_id = file_info.get("blob_id")
    if not blob_id and isinstance(file_info.get("lfs"), dict):
        blob_id = file_info["lfs"].get("oid")

    os.makedirs(model_dir, exist_ok=True)
    create_modelfile(huggingface_path=repo, From=local_basename, model_name=model_name)

    # Check if the complete file is already present on disk
    if os.path.exists(local_filename) and os.path.getsize(local_filename) == total_size:
        _remove_file_quietly(part_filename)
        _remove_file_quietly(meta_filename)
        completed_info = {
            "status": "completed",
            "progress": 100,
            "downloaded_bytes": total_size,
            "total_bytes": total_size,
            "resumed_from_bytes": 0,
            "resumable": False,
            "repo": repo,
            "file": file,
            "error": None,
        }
        with variables.downloads_lock:
            variables.active_downloads[model_name] = completed_info
        return ("already_completed", f"Model {local_basename} is already downloaded.", completed_info)

    existing_size, _ = _get_valid_partial_size(
        part_filename, meta_filename, repo, file, total_size, blob_id=blob_id
    )
    initial_progress = min(100, int((existing_size / total_size) * 100))

    with variables.downloads_lock:
        # Double-check after remote lookup in case another request started concurrently
        existing = variables.active_downloads.get(model_name)
        if existing and existing.get("status") == "downloading":
            return (
                "already_downloading",
                f"Downloading {file} ({existing['total_bytes'] / (1024**2):.2f} MB) is already running in background...",
                existing,
            )

        cancel_entry = {"event": threading.Event(), "action": None}
        variables.download_cancel_events[model_name] = cancel_entry

        status_info = {
            "status": "downloading",
            "progress": initial_progress,
            "downloaded_bytes": existing_size,
            "total_bytes": total_size,
            "resumed_from_bytes": existing_size,
            "resumable": False,
            "repo": repo,
            "file": file,
            "error": None,
        }
        variables.active_downloads[model_name] = status_info

        t = threading.Thread(
            target=download_thread_func,
            args=(repo, file, model_name, local_filename, total_size, blob_id, cancel_entry),
            daemon=True,
        )
        t.start()

    if existing_size > 0:
        msg = (
            f"Resuming {file} from {existing_size / (1024**2):.2f} MB / "
            f"{total_size / (1024**2):.2f} MB ({initial_progress}%)..."
        )
        return ("resumed", msg, status_info)

    return ("started", f"Downloading {file} ({total_size / (1024**2):.2f} MB)...", status_info)


# route to pull a model
@app.route('/pull', methods=['POST'])
def pull_model():
    @stream_with_context
    def generate_progress():
        data = request.get_json(force=True)
        model_spec = data.get("model") or data.get("name")
        if not model_spec:
            yield "Error: Model not specified.\n"
            return

        splitted = model_spec.split('/')
        if len(splitted) < 3:
            yield f"Error: Invalid path '{model_spec}'\n"
            return

        # Check if custom name provided:
        file = '/'.join(splitted[2:])
        model_name = data.get("model_name") or os.path.basename(file)
        repo = f"{splitted[0]}/{splitted[1]}"

        try:
            state, message, _ = _start_or_resume_download(repo, file, model_name)
            if state == "error":
                yield f"{message}\n"
                return
            if state == "already_completed":
                yield f"{message}\n"
                yield "100%\n"
                return

            yield f"{message}\n"

            # Stream progress to this client
            last_progress = -1
            while True:
                info = variables.active_downloads.get(model_name)
                if info is None:
                    yield "Download cancelled.\n"
                    break
                if info["progress"] != last_progress:
                    last_progress = info["progress"]
                    yield f"{last_progress}%\n"
                if info["status"] in ("completed", "failed", "paused"):
                    if info["status"] == "failed":
                        yield f"Error during download: {info['error']}\n"
                    elif info["status"] == "paused":
                        yield f"Download paused at {info['progress']}%.\n"
                    break
                time.sleep(0.5)

        except Exception as e:
            yield f"Error: {str(e)}\n"

    # Use the appropriate content type for streaming responses
    is_ollama_request = request.path.startswith('/api/')
    content_type = 'application/x-ndjson' if is_ollama_request else 'text/plain'
    return Response(generate_progress(), content_type=content_type)


# routes to check pull progress
@app.route('/pull/progress', methods=['GET'])
@app.route('/api/pull/progress', methods=['GET'])
def pull_progress():
    _discover_resumable_downloads()
    model_name = request.args.get('model', request.args.get('model_name'))

    if model_name:
        if model_name in variables.active_downloads:
            return jsonify(variables.active_downloads[model_name]), 200
        else:
            return jsonify({"error": f"No download found for model '{model_name}'"}), 404

    return jsonify(variables.active_downloads), 200


@app.route('/pull/pause', methods=['POST'])
@app.route('/api/pull/pause', methods=['POST'])
def pull_pause():
    data = request.get_json(force=True, silent=True) or {}
    model_name = data.get('model') or data.get('model_name')
    if not model_name:
        return jsonify({"error": "Model not specified."}), 400

    with variables.downloads_lock:
        info = variables.active_downloads.get(model_name)
        cancel_entry = variables.download_cancel_events.get(model_name)
        if not info or info.get("status") != "downloading" or not cancel_entry:
            return jsonify({"error": f"No active download for model '{model_name}'"}), 404

        cancel_entry["action"] = "pause"
        cancel_entry["event"].set()

    return jsonify({"status": "pausing", "model": model_name}), 200


@app.route('/pull/resume', methods=['POST'])
@app.route('/api/pull/resume', methods=['POST'])
def pull_resume():
    _discover_resumable_downloads()
    data = request.get_json(force=True, silent=True) or {}
    model_name = data.get('model') or data.get('model_name')
    if not model_name:
        return jsonify({"error": "Model not specified."}), 400

    info = variables.active_downloads.get(model_name)
    repo = data.get("repo") or (info.get("repo") if info else None)
    file = data.get("file") or (info.get("file") if info else None)

    if not repo or not file:
        return jsonify({"error": f"No resumable download found for model '{model_name}'"}), 404

    try:
        state, message, status_info = _start_or_resume_download(repo, file, model_name)
        if state == "error":
            return jsonify({"error": message}), 500
        return jsonify({"state": state, "message": message, "download": status_info}), 200
    except Exception as e:
        logger.error(f"Error resuming download for {model_name}: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/pull/cancel', methods=['POST', 'DELETE'])
@app.route('/api/pull/cancel', methods=['POST', 'DELETE'])
def pull_cancel():
    _discover_resumable_downloads()
    data = request.get_json(force=True, silent=True) or {}
    model_name = data.get('model') or data.get('model_name')
    if not model_name:
        return jsonify({"error": "Model not specified."}), 400

    with variables.downloads_lock:
        cancel_entry = variables.download_cancel_events.get(model_name)
        info = variables.active_downloads.get(model_name)
        if cancel_entry and info and info.get("status") == "downloading":
            cancel_entry["action"] = "cancel"
            cancel_entry["event"].set()
            return jsonify({"status": "cancelling", "model": model_name}), 200

        variables.active_downloads.pop(model_name, None)

    # Delete any partial files left on disk for paused/failed downloads
    model_dir = os.path.join(rkllama.config.get_path("models"), model_name)
    if os.path.isdir(model_dir):
        for fname in os.listdir(model_dir):
            if fname.endswith(".part") or fname.endswith(".part.json"):
                _remove_file_quietly(os.path.join(model_dir, fname))
        _cleanup_empty_model_dir(model_dir)

    return jsonify({"status": "cancelled", "model": model_name}), 200


# ── Custom Model Upload Routes (Chunked Resumable + Single-Request Multipart) ──

_UPLOAD_MODELFILE_OPTION_KEYS = (
    "system",
    "num_ctx",
    "temperature",
    "max_new_tokens",
    "enable_thinking",
    "top_k",
    "top_p",
    "repeat_penalty",
    "frequency_penalty",
    "presence_penalty",
    "mirostat",
    "mirostat_tau",
    "mirostat_eta",
    "system_prompt",
    "prompt_prefix",
    "prompt_postfix",
    "image_width",
    "image_height",
    "n_image_tokens",
    "img_start",
    "img_end",
    "img_content",
    "audio_start",
    "audio_end",
    "audio_content",
    "vision_encoder",
    "audio_encoder",
    "enable_prompt_cache",
)


def _extract_upload_modelfile_options(source):
    opts = {}
    if not isinstance(source, dict):
        return opts
    for key in _UPLOAD_MODELFILE_OPTION_KEYS:
        val = source.get(key)
        if val is not None and str(val).strip() != "":
            opts[key] = val
    return opts


def _unload_if_loaded_for_upload(model_name):
    if variables.worker_manager_rkllm.exists_model_loaded(model_name):
        unload_model(model_name)


@app.route('/api/upload/init', methods=['POST'])
def upload_init_route():
    data = request.get_json(force=True, silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Invalid JSON payload."}), 400

    models_dir = rkllama.config.get_path("models")
    files = data.get("files") or []
    raw_name = data.get("model_name") if "model_name" in data else data.get("name")
    if raw_name is None:
        model_name = ""
        if isinstance(files, list):
            weight_item = next((f for f in files if isinstance(f, dict) and f.get("role") == "weight"), None)
            if weight_item and weight_item.get("filename"):
                model_name = os.path.splitext(os.path.basename(weight_item["filename"]))[0]
    else:
        model_name = str(raw_name).strip()

    mf_opts = _extract_upload_modelfile_options(data.get("modelfile_options") or data)
    overwrite_raw = data.get("overwrite", False)
    overwrite = overwrite_raw if isinstance(overwrite_raw, bool) else bool(strtobool(str(overwrite_raw)))

    try:
        session = init_upload_session(
            models_dir=models_dir,
            model_name=model_name,
            files=files,
            huggingface_path=data.get("huggingface_path", ""),
            copy_tokenizer_from=data.get("copy_tokenizer_from", ""),
            overwrite=overwrite,
            modelfile_options=mf_opts,
            chunk_size=data.get("chunk_size") or 16 * 1024 * 1024,
        )
        return jsonify(session), 201
    except UploadError as exc:
        return jsonify({"error": str(exc)}), exc.status_code
    except Exception as exc:
        logger.exception("Unexpected error initializing upload session")
        return jsonify({"error": f"Failed to initialize upload: {exc}"}), 500


@app.route('/api/upload/<upload_id>/chunk', methods=['PUT'])
def upload_chunk_route(upload_id):
    file_id = request.args.get("file") or request.args.get("file_id")
    offset = request.args.get("offset", "0")
    if not file_id:
        return jsonify({"error": "Missing 'file' query parameter."}), 400

    models_dir = rkllama.config.get_path("models")
    try:
        result = write_upload_chunk(
            models_dir=models_dir,
            upload_id=upload_id,
            file_id=file_id,
            offset=offset,
            stream=request.stream,
            content_length=request.content_length,
        )
        return jsonify(result), 200
    except UploadError as exc:
        return jsonify({"error": str(exc)}), exc.status_code
    except Exception as exc:
        logger.exception("Unexpected error writing upload chunk for %s", upload_id)
        return jsonify({"error": f"Failed to write chunk: {exc}"}), 500


@app.route('/api/upload/<upload_id>/complete', methods=['POST'])
def upload_complete_route(upload_id):
    models_dir = rkllama.config.get_path("models")
    try:
        result = complete_upload_session(
            models_dir=models_dir,
            upload_id=upload_id,
            unload_fn=_unload_if_loaded_for_upload,
            invalidate_cache_fn=EndpointHandler.invalidate_tokenizer_cache,
            create_modelfile_fn=create_modelfile,
        )
        return jsonify(result), 200
    except UploadError as exc:
        return jsonify({"error": str(exc)}), exc.status_code
    except Exception as exc:
        logger.exception("Unexpected error completing upload %s", upload_id)
        return jsonify({"error": f"Failed to finalize upload: {exc}"}), 500


@app.route('/api/upload/<upload_id>', methods=['GET'])
def upload_status_route(upload_id):
    models_dir = rkllama.config.get_path("models")
    try:
        session = get_upload_session(models_dir, upload_id)
        return jsonify(session), 200
    except UploadError as exc:
        return jsonify({"error": str(exc)}), exc.status_code


@app.route('/api/upload/sessions', methods=['GET'])
def upload_sessions_route():
    models_dir = rkllama.config.get_path("models")
    return jsonify({"sessions": list_upload_sessions(models_dir)}), 200


@app.route('/api/upload/<upload_id>', methods=['DELETE'])
def upload_cancel_route(upload_id):
    models_dir = rkllama.config.get_path("models")
    try:
        result = cancel_upload_session(models_dir, upload_id)
        return jsonify(result), 200
    except UploadError as exc:
        return jsonify({"error": str(exc)}), exc.status_code


@app.route('/api/upload', methods=['POST'])
def upload_simple_route():
    """Single-request multipart/form-data model upload endpoint (curl-friendly)."""
    models_dir = rkllama.config.get_path("models")

    primary_storage = request.files.get("model_file") or request.files.get("file")
    if primary_storage is None or not primary_storage.filename:
        return jsonify({"error": "Missing required 'model_file' (.rkllm or .gguf) upload."}), 400

    staged_inputs = []

    def _measure_and_add(storage, role):
        if storage is None or not storage.filename:
            return
        fname = os.path.basename(storage.filename)
        storage.stream.seek(0, os.SEEK_END)
        fsize = storage.stream.tell()
        storage.stream.seek(0)
        staged_inputs.append((role, fname, fsize, storage.stream))

    _measure_and_add(primary_storage, "weight")
    for enc in request.files.getlist("rknn_file") + request.files.getlist("encoder_file"):
        _measure_and_add(enc, "encoder")
    for comp in request.files.getlist("companion_files") + request.files.getlist("companion_file"):
        _measure_and_add(comp, "companion")
    for tok in request.files.getlist("tokenizer_files") + request.files.getlist("tokenizer_file"):
        _measure_and_add(tok, "tokenizer")
    mf_storage = request.files.get("modelfile")
    if mf_storage and mf_storage.filename:
        _measure_and_add(mf_storage, "modelfile")

    model_name = (request.form.get("model_name") or request.form.get("name") or "").strip()
    if not model_name:
        model_name = os.path.splitext(os.path.basename(primary_storage.filename))[0]

    overwrite_val = request.form.get("overwrite", "false")
    try:
        overwrite = bool(strtobool(str(overwrite_val)))
    except ValueError:
        overwrite = False

    mf_opts = _extract_upload_modelfile_options(dict(request.form))
    file_descriptors = [
        {"role": role, "filename": fname, "size": fsize}
        for role, fname, fsize, _ in staged_inputs
    ]

    upload_id = None
    try:
        session = init_upload_session(
            models_dir=models_dir,
            model_name=model_name,
            files=file_descriptors,
            huggingface_path=request.form.get("huggingface_path", ""),
            copy_tokenizer_from=request.form.get("copy_tokenizer_from", ""),
            overwrite=overwrite,
            modelfile_options=mf_opts,
        )
        upload_id = session["upload_id"]
        for role, fname, fsize, fstream in staged_inputs:
            fid = f"{role}:{fname}"
            if role == "companion" and fname.lower() == "config.ini":
                fid = "companion:config.ini"
            write_upload_chunk(
                models_dir=models_dir,
                upload_id=upload_id,
                file_id=fid,
                offset=0,
                stream=fstream,
                content_length=fsize,
            )
        result = complete_upload_session(
            models_dir=models_dir,
            upload_id=upload_id,
            unload_fn=_unload_if_loaded_for_upload,
            invalidate_cache_fn=EndpointHandler.invalidate_tokenizer_cache,
            create_modelfile_fn=create_modelfile,
        )
        return jsonify(result), 200
    except UploadError as exc:
        if upload_id:
            try:
                cancel_upload_session(models_dir, upload_id)
            except Exception:
                pass
        return jsonify({"error": str(exc)}), exc.status_code
    except Exception as exc:
        if upload_id:
            try:
                cancel_upload_session(models_dir, upload_id)
            except Exception:
                pass
        logger.exception("Unexpected error during multipart model upload")
        return jsonify({"error": f"Upload failed: {exc}"}), 500


# Route for loading a model into the NPU
@app.route('/load_model', methods=['POST'])
def load_model_route():
    
    data = request.get_json(force=True)
    model_name = data.get('model_name', None)
    if model_name is None:
        return jsonify({"error": "Please enter the name of the model to be loaded."}), 400

    request_options = dict(data.get("options") or {})
    if "num_ctx" in data and data["num_ctx"] is not None:
        request_options["num_ctx"] = data["num_ctx"]
    force_reload = bool(data.get("force_reload", False))

    requested_num_ctx = None
    if "num_ctx" in request_options and str(request_options["num_ctx"]).strip():
        try:
            requested_num_ctx = int(float(request_options["num_ctx"]))
        except (ValueError, TypeError):
            return jsonify({"error": f"Invalid num_ctx value: {request_options['num_ctx']}"}), 400

    # Check if model is currently loaded
    if variables.worker_manager_rkllm.exists_model_loaded(model_name):
        worker = variables.worker_manager_rkllm.workers.get(model_name)
        loaded_ctx = getattr(getattr(worker, "worker_model_info", None), "num_ctx", None)
        needs_reload = force_reload or (requested_num_ctx is not None and loaded_ctx is not None and requested_num_ctx != loaded_ctx)
        if not needs_reload:
            return jsonify({
                "error": "A model is already loaded. Nothing to do.",
                "context_length": loaded_ctx,
            }), 200
        logger.info(f"Reloading model '{model_name}' (loaded_ctx={loaded_ctx}, requested_ctx={requested_num_ctx}, force={force_reload})")
        unload_model(model_name)

    # Check if other params like "from" or "huggingface_path" for create modelfile
    if "from" in data or "huggingface_path" in data:
        _, error = load_model(
            model_name,
            From=data.get("from"),
            huggingface_path=data.get("huggingface_path"),
            request_options=request_options or None,
        )
    else:
        _, error = load_model(model_name, request_options=request_options or None)

    if error:
        return jsonify({"error": error}), 400

    worker = variables.worker_manager_rkllm.workers.get(model_name)
    loaded_ctx = getattr(getattr(worker, "worker_model_info", None), "num_ctx", None)
    return jsonify({
        "message": f"Model {model_name} loaded successfully.",
        "context_length": loaded_ctx,
    }), 200

# Route to unload a model from the NPU
@app.route('/unload_model', methods=['POST'])
def unload_model_route():
    
    data = request.get_json(force=True)
    model_name = data.get('model_name', None)
    if model_name is None:
        return jsonify({"error": "Please enter the name of the model to be unloaded."}), 400
    
    if not variables.worker_manager_rkllm.exists_model_loaded(model_name):   
        return jsonify({"error": f"No model {model_name} are currently loaded."}), 400

    unload_model(model_name)
    return jsonify({"message": f"Model {model_name} successfully unloaded!"}), 200


# Route to unload all models from the NPU
@app.route('/unload_models', methods=['POST'])
def unload_models_route():
    variables.worker_manager_rkllm.stop_all()
    return jsonify({"message": "Models successfully unloaded!"}), 200


@app.route('/api/abort', methods=['POST'])
def abort_inference_route():
    data = request.get_json(silent=True) or {}
    model_name = data.get('model') or data.get('model_name')
    workers = variables.worker_manager_rkllm.workers

    if model_name:
        worker = workers.get(model_name)
        if worker is None:
            return jsonify({"aborted": False, "message": f"Model '{model_name}' is not currently loaded."}), 404
        worker.abort_flag.value = True
        return jsonify({"aborted": True, "model": model_name}), 200

    aborted_models = []
    for name, worker in list(workers.items()):
        worker.abort_flag.value = True
        aborted_models.append(name)
    return jsonify({"aborted": True, "models": aborted_models}), 200

# Route to retrieve the current models
@app.route('/current_models', methods=['GET'])
@app.route('/api/ps', methods=['GET'])
def get_current_models():
    
    # Get the models info from Modelfile and HF
    models_dir = rkllama.config.get_path("models")
    models_info = {}
    for subdir in os.listdir(models_dir):
        subdir_path = os.path.join(models_dir, subdir)
        if os.path.isdir(subdir_path):
            for file in os.listdir(subdir_path):
                if file.endswith(".rkllm") or file.endswith(".gguf"):
                    size = os.path.getsize(os.path.join(subdir_path, file))
                    
                    # Extract parameter size and quantization details if available
                    model_details = extract_model_details(file)
                    
                    models_info[subdir] = {
                        "name": subdir,        # Use simplified name like qwen:3b
                        "model": subdir,       # Match Ollama's format
                        "modified_at": datetime.datetime.fromtimestamp(
                            os.path.getmtime(os.path.join(subdir_path, file))
                        ).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                        "size": size,
                        "digest": "",               # Ollama field (not used but included for compatibility)
                        "details": {
                            "format": "rkllm" if file.endswith(".rkllm") else "gguf",
                            "family": "llama",      # Default family
                            "parameter_size": model_details.get("parameter_size", "Unknown"),
                            "quantization_level": model_details.get("quantization_level", "Unknown")
                        }
                    }
                    break

    # Loop over the models currently running
    models_running = []
    for model in variables.worker_manager_rkllm.workers.keys():
        worker_model_info = variables.worker_manager_rkllm.workers[model].worker_model_info
        model_info = {
                    "name": model,
                    "model": model,
                    "size": worker_model_info.size,
                    "digest": models_info[model]["digest"] if model in models_info.keys() else None,
                    "details": {
                        "parent_model": "",
                        "format": models_info[model]["details"]["format"] if model in models_info.keys() else "rknn",
                        "family": models_info[model]["details"]["family"] if model in models_info.keys() else "rockchip",
                        "families": [
                            models_info[model]["details"]["family"] if model in models_info.keys() else "rockchip"
                        ],
                        "parameter_size": models_info[model]["details"]["parameter_size"] if model in models_info.keys() else None,
                        "quantization_level": models_info[model]["details"]["quantization_level"] if model in models_info.keys() else None
                    },
                    "expires_at": worker_model_info.expires_at.strftime('%Y-%m-%d %H:%M:%S.%f'),
                    "loaded_at": worker_model_info.loaded_at.strftime('%Y-%m-%d %H:%M:%S.%f'),
                    "base_domain_id": worker_model_info.base_domain_id,
                    "last_call": worker_model_info.last_call.strftime('%Y-%m-%d %H:%M:%S.%f'),
                    "loaded_by": getattr(worker_model_info, 'loaded_by', 'unknown'),
                    "context_length": getattr(worker_model_info, 'num_ctx', None)
                    }
        models_running.append(model_info)

    return jsonify({ "models" : models_running}), 200
    
    

# Route to make a request to the model
@app.route('/generate', methods=['POST'])
def recevoir_message():
    global modele_rkllm

    if not modele_rkllm:
        return jsonify({"error": "No models are currently loaded."}), 400

    # define modelfile path
    modelfile = os.path.join(modele_rkllm.model_dir, "Modelfile")

    return Request(modele_rkllm, modelfile)


# OpenAI API compatibility routes

@app.route('/v1/models', methods=['GET'])
def list_openai_models():
    # Return models in OpenAI API format
    models_dir = rkllama.config.get_path("models")
    
    # Check if models exists
    if not os.path.exists(models_dir):
        return jsonify({"object": "list", "data": []}), 200

    # Loop over the available models 
    models = []
    for subdir in os.listdir(models_dir):
        if subdir.startswith("."):
            continue
        subdir_path = os.path.join(models_dir, subdir)
        if os.path.isdir(subdir_path):
            for file in os.listdir(subdir_path):
                if file.endswith(".rkllm") or file.endswith(".rknn") or file.endswith(".gguf") or file in ("unet","whisper.ini","mms_tts.json","omniasr.txt", "piper.json") : # Include Stable Diffusion models and other rknn models
                    models.append({
                        "id": subdir,      
                        "object": "model",      
                        "created": int(datetime.datetime.fromtimestamp(
                            os.path.getmtime(os.path.join(subdir_path, file))
                        ).timestamp()),
                        "owned_by": "rkllama"
                    })
                    break

    return jsonify({"object": "list", "data": models}), 200


# Default route
@app.route('/v1/models/<model_name>', methods=['GET'])
def list_openai_model(model_name):
    
    # Return models in OpenAI API format
    models_dir = rkllama.config.get_path("models")
    
    # Check if models exists
    if not os.path.exists(models_dir):
        return jsonify({"error": f"Model '{model_name}' not found"}), 404

    # Loop over the available models to search for the required one
    for subdir in os.listdir(models_dir):
        if subdir.startswith("."):
            continue
        subdir_path = os.path.join(models_dir, subdir)
        if os.path.isdir(subdir_path):
            for file in os.listdir(subdir_path):
                if file.endswith(".rkllm") or file.endswith(".gguf") or file == "unet": # Include Stable Diffusion models
                    if subdir == model_name:
                       return jsonify({
                          "id": subdir,      
                          "object": "model",      
                          "created": int(datetime.datetime.fromtimestamp(
                            os.path.getmtime(os.path.join(subdir_path, file))
                           ).timestamp()),
                          "owned_by": "rkllama"
                    }), 200     
                    
    return jsonify({"error": f"Model '{model_name}' not found"}), 404


# Ollama API compatibility routes

@app.route('/api/tags', methods=['GET'])
def list_ollama_models():
    # Return models in Ollama API format
    models_dir = rkllama.config.get_path("models")
    
    if not os.path.exists(models_dir):
        return jsonify({"models": []}), 200

    models = []
    for subdir in os.listdir(models_dir):
        if subdir.startswith("."):
            continue
        subdir_path = os.path.join(models_dir, subdir)
        if os.path.isdir(subdir_path):
            for file in os.listdir(subdir_path):
                if file.endswith(".rkllm") or file.endswith(".gguf"):
                    size = os.path.getsize(os.path.join(subdir_path, file))
                    
                    # Extract parameter size and quantization details if available
                    model_details = extract_model_details(file)
                    modalities = get_model_modalities(subdir, models_dir)
                    
                    models.append({
                        "name": subdir,        # Use simplified name like qwen:3b
                        "model": subdir,       # Match Ollama's format
                        "modified_at": datetime.datetime.fromtimestamp(
                            os.path.getmtime(os.path.join(subdir_path, file))
                        ).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                        "size": size,
                        "digest": "",               # Ollama field (not used but included for compatibility)
                        "modalities": modalities,
                        "details": {
                            "format": "rkllm" if file.endswith(".rkllm") else "gguf" ,
                            "family": "llama",      # Default family
                            "parameter_size": model_details.get("parameter_size", "Unknown"),
                            "quantization_level": model_details.get("quantization_level", "Unknown")
                        }
                    })
                    break

    return jsonify({"models": models}), 200

@app.route('/api/show', methods=['POST'])
def show_model_info():

    ##### Github Copilot Start Workaround
    request_data = request.get_data().decode('UTF-8')
    request_data = request_data.replace("\'", "\"")  
    data = json.loads(request_data) if request_data else {}
    model_name = data.get('name') if "name" in data else data.get('model')
    ##### # Github Copilot End

    # Remove possible namespace in model name. Ollama API allows namespace/model
    model_name = re.search(r'/(.*)', model_name).group(1) if re.search(r'/', model_name) else model_name

    if DEBUG_MODE:
        logger.debug(f"API show request data: {data}")
    
    if not model_name:
        return jsonify({"error": "Missing model name"}), 400
    
    model_dir = os.path.join(rkllama.config.get_path("models"), model_name)

    if not os.path.exists(model_dir):
        return jsonify({"error": f"Model '{model_name}' not found"}), 404

    model_rkllm = find_rkllm_model_name(model_dir)

    # Read modelfile content if available
    modelfile_path = os.path.join(model_dir, "Modelfile")
    modelfile_content = ""
    system_prompt = ""
    template = "{{ .Prompt }}"
    license_text = ""
    huggingface_path = None
    
    if os.path.exists(modelfile_path):
        with open(modelfile_path, "r") as f:
            modelfile_content = f.read()
            
            # Extract system prompt if available
            system_match = re.search(r'SYSTEM="(.*?)"', modelfile_content, re.DOTALL)
            if system_match:
                system_prompt = system_match.group(1).strip()
            
            # Check for template pattern
            template_match = re.search(r'TEMPLATE="(.*?)"', modelfile_content, re.DOTALL)
            if template_match:
                template = template_match.group(1).strip()
            
            # Check for LICENSE pattern (some modelfiles have this)
            license_match = re.search(r'LICENSE="(.*?)"', modelfile_content, re.DOTALL)
            if license_match:
                license_text = license_match.group(1).strip()
            
            # Extract HuggingFace path for API access
            hf_path_match = re.search(r'HUGGINGFACE_PATH="(.*?)"', modelfile_content, re.DOTALL)
            if hf_path_match:
                huggingface_path = hf_path_match.group(1).strip()
            
            # Extract temperature if available
            temp_match = re.search(r'TEMPERATURE=(\d+\.?\d*)', modelfile_content)
            if temp_match:
                try:
                    temperature = float(temp_match.group(1))
                except ValueError:
                    pass
    
    # Find the .rkllm file
    model_file = None
    for file in os.listdir(model_dir):
        if file.endswith(".rkllm") or file.endswith(".gguf"):
            model_file = file
            break
    
    if not model_file:
        return jsonify({"error": f"Model file not found in '{model_name}' directory"}), 404
    
    file_path = os.path.join(model_dir, model_file)
    size = os.path.getsize(file_path)
    
    # Extract model details
    model_details = extract_model_details(model_rkllm or model_file)
    parameter_size = model_details.get("parameter_size", "Unknown")
    quantization_level = model_details.get("quantization_level", "Unknown")
    
    # Determine model family based on name patterns
    family = "llama"  # default family
    families = ["llama"]
    
    # Try to get enhanced information from Hugging Face API
    hf_metadata = get_huggingface_model_info(huggingface_path) if huggingface_path else None
    
    # Use HF metadata to improve model info if available
    if hf_metadata:
        # Extract tags from HF metadata
        tags = hf_metadata.get('tags', [])
        
        # Better determine model family based on HF tags or architecture field
        if hf_metadata.get('architecture') == 'qwen' or 'qwen' in tags or 'qwen2' in tags:
            family = "qwen2"
            families = ["qwen2"]
        elif hf_metadata.get('architecture') == 'mistral' or 'mistral' in tags:
            family = "mistral"
            families = ["mistral"]
        elif hf_metadata.get('architecture') == 'deepseek' or 'deepseek' in tags:
            family = "deepseek"
            families = ["deepseek"]
        elif hf_metadata.get('architecture') == 'phi' or 'phi' in tags:
            family = "phi"
            families = ["phi"]
        elif hf_metadata.get('architecture') == 'gemma' or 'gemma' in tags:
            family = "gemma"
            families = ["gemma"]
        elif 'tinyllama' in tags:
            family = "tinyllama"
            families = ["tinyllama", "llama"]
        elif any('llama-3' in tag for tag in tags) or any('llama3' in tag for tag in tags):
            family = "llama3"
            families = ["llama3", "llama"]
        elif any('llama-2' in tag for tag in tags) or any('llama2' in tag for tag in tags):
            family = "llama2"
            families = ["llama2", "llama"]
        
        # Extract model card metadata
        model_card = hf_metadata.get('cardData', {})
        
        # Better parameter size from HF metadata
        parameter_count = None
        if 'params' in model_card:
            try:
                params = int(model_card['params'])
                if params >= 1_000_000_000:
                    parameter_size = f"{params/1_000_000_000:.1f}B".replace('.0B', 'B')
                    # Also store the raw parameter count for model_info
                    parameter_count = params
            except (ValueError, TypeError):
                parameter_count = None
        else:
            parameter_count = None
        
        # Extract quantization info
        if 'quantization' in hf_metadata:
            quantization_level = hf_metadata['quantization']
        
        # Better license information
        if 'license' in hf_metadata and not license_text:
            license_text = hf_metadata['license']
    else:
        # Fallback to pattern matching if no HF metadata
        if re.search(r'(?i)Qwen', model_name):
            family = "qwen2"
            families = ["qwen2"]
        elif re.search(r'(?i)Mistral', model_name):
            family = "mistral"
            families = ["mistral"]
        elif re.search(r'(?i)DeepSeek', model_name):
            family = "deepseek"
            families = ["deepseek"]
        elif re.search(r'(?i)Phi', model_name):
            family = "phi"
            families = ["phi"]
        elif re.search(r'(?i)Gemma', model_name):
            family = "gemma"
            families = ["gemma"]
        elif re.search(r'(?i)TinyLlama', model_name):
            family = "tinyllama"
            families = ["tinyllama", "llama"]
        elif re.search(r'(?i)Llama[-_]?3', model_name):
            family = "llama3"
            families = ["llama3", "llama"]
        elif re.search(r'(?i)Llama[-_]?2', model_name):
            family = "llama2"
            families = ["llama2", "llama"]
        
        parameter_count = None
    
    # Convert modelfile to Ollama-compatible format
    ollama_modelfile = f"# Modelfile generated by \"ollama show\"\n"
    ollama_modelfile += f"# To build a new Modelfile based on this, replace FROM with:\n"
    ollama_modelfile += f"# FROM {model_name}\n\n"
    
    # Change this section to use a more compatible FROM format
    # Instead of absolute paths, use the model file name which is more compatible with Ollama
    # Original: model_blob_path = f"{model_dir}/{model_file}"
    
    if DEBUG_MODE:
        # In debug mode, use absolute paths to help with troubleshooting
        model_blob_path = f"{model_dir}/{model_file}"
        ollama_modelfile += f"FROM {model_blob_path}\n"
    else:
        # In normal mode, use the simplified name format that Ollama clients expect
        ollama_modelfile += f"FROM {model_name}\n"
    
    if template != "{{ .Prompt }}":
        ollama_modelfile += f'TEMPLATE """{template}"""\n'
    
    if system_prompt:
        ollama_modelfile += f'SYSTEM "{system_prompt}"\n'
    
    if license_text:
        ollama_modelfile += f'LICENSE """{license_text}"""\n'
    
    # Additional model info from HF
    model_description = ""
    repo_url = None
    if hf_metadata:
        model_description = hf_metadata.get('description', '').strip()
        
        # Add description comment to modelfile if available
        if model_description:
            desc_lines = model_description.split('\n')
            desc_comment = '\n'.join([f"# {line}" for line in desc_lines[:5]])  # First 5 lines only
            ollama_modelfile = desc_comment + "\n\n" + ollama_modelfile
        
        # Extract repo URL if available
        if huggingface_path:
            repo_url = f"https://huggingface.co/{huggingface_path}"
    
    # Parse parameter size into numeric format
    numeric_param_size = None
    if parameter_size != "Unknown":
        param_match = re.search(r'(\d+\.?\d*)B', parameter_size)
        if param_match:
            try:
                size_in_billions = float(param_match.group(1))
                numeric_param_size = int(size_in_billions * 1_000_000_000)
            except ValueError:
                pass
    
    # Use parameter_count from HF metadata if available, otherwise use parsed value
    if parameter_count is None and numeric_param_size is not None:
        parameter_count = numeric_param_size
    elif parameter_count is None:
        # Default fallback
        if "7B" in model_name or "7b" in model_name:
            parameter_count = 7000000000
        elif "3B" in model_name or "3b" in model_name:
            parameter_count = 3000000000
        elif "1.5B" in model_name or "1.5b" in model_name:
            parameter_count = 1500000000
        else:
            parameter_count = 0
    
    # Extract base model name (without fine-tuning suffixes)
    base_name = model_name.split('-')[0]
    
    # Determine finetune type if present
    finetune = None
    if "instruct" in model_name.lower():
        finetune = "Instruct"
    elif "chat" in model_name.lower():
        finetune = "Chat"
    
    # Build a more complete model_info dict with architecture details
    model_info = {
        "general.architecture": family,
        "general.base_model.0.name": f"{base_name} {parameter_size}",
        "general.base_model.0.organization": family.capitalize(),
        "general.basename": base_name,
        "general.file_type": 15,  # RKLLM file type
        "general.parameter_count": parameter_count,
        "general.quantization_version": 2,
        "general.size_label": parameter_size,
        "general.tags": ["chat", "text-generation"],
        "general.type": "model",
        "tokenizer.ggml.pre": family
    }
    
    # Add repo URL if available
    if repo_url:
        model_info["general.base_model.0.repo_url"] = repo_url
        model_info["general.base_model.count"] = 1
    
    # Add finetune info if available
    if finetune:
        model_info["general.finetune"] = finetune
    
    # Add license info if available
    if license_text:
        license_name = "other"
        license_link = ""
        
        # Try to detect common licenses
        if "apache" in license_text.lower():
            license_name = "apache-2.0"
        elif "mit" in license_text.lower():
            license_name = "mit"
        elif "qwen research" in license_text.lower():
            license_name = "qwen-research"
        
        if huggingface_path:
            license_link = f"https://huggingface.co/{huggingface_path}/blob/main/LICENSE"
        
        model_info["general.license"] = license_name
        if license_link:
            model_info["general.license.link"] = license_link
        model_info["general.license.name"] = license_name
    
    # Add language info if we can detect it
    if hf_metadata and 'languages' in hf_metadata:
        model_info["general.languages"] = hf_metadata['languages']
    else:
        # Default to English
        model_info["general.languages"] = ["en"]
    
    # Add architecture-specific parameters based on model family
    if family == "qwen2":
        model_info.update({
            "qwen2.attention.head_count": 16,
            "qwen2.attention.head_count_kv": 2,
            "qwen2.attention.layer_norm_rms_epsilon": 0.000001,
            "qwen2.block_count": 36 if "3B" in parameter_size else 24,
            "qwen2.context_length": 32768,
            "qwen2.embedding_length": 2048 if "3B" in parameter_size else 1536,
            "qwen2.feed_forward_length": 11008 if "3B" in parameter_size else 8192,
            "qwen2.rope.freq_base": 1000000
        })
    elif family == "llama" or family == "llama2" or family == "llama3":
        model_info.update({
            f"{family}.attention.head_count": 32,
            f"{family}.attention.head_count_kv": 4,
            f"{family}.attention.layer_norm_rms_epsilon": 0.000001,
            f"{family}.block_count": 32,
            f"{family}.context_length": 4096,
            f"{family}.embedding_length": 4096,
            f"{family}.feed_forward_length": 11008,
            f"{family}.rope.freq_base": 10000
        })
    elif family == "mistral":
        model_info.update({
            "mistral.attention.head_count": 32,
            "mistral.attention.head_count_kv": 8,
            "mistral.attention.layer_norm_rms_epsilon": 0.000001,
            "mistral.block_count": 32,
            "mistral.context_length": 8192,
            "mistral.embedding_length": 4096,
            "mistral.feed_forward_length": 14336
        })
    
    # Calculate modified timestamp
    modified_at = datetime.datetime.fromtimestamp(
        os.path.getmtime(file_path)
    ).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    
    # Format parameters string nicely
    parameters_str = parameter_size
    if parameters_str == "Unknown" and parameter_count:
        if parameter_count >= 1_000_000_000:
            parameters_str = f"{parameter_count/1_000_000_000:.1f}B".replace('.0B', 'B')
        else:
            parameters_str = f"{parameter_count/1_000_000:.1f}M".replace('.0M', 'M')
    
    # Capabilities based on model family and detected multimodal encoders
    modalities = get_model_modalities(model_name, rkllama.config.get_path("models"))
    capabilities = ["completion"]
    if family in ["qwen2", "phi", "llama3", "mistral"]:
        capabilities.append("tools")
    if modalities.get("vision"):
        capabilities.append("vision")
    if modalities.get("audio"):
        capabilities.append("audio")
	
    model_format = "rkllm" if model_file.endswith(".rkllm") else "gguf"
    if model_format == "gguf":
        tokenizer_source = "embedded"
    elif EndpointHandler.has_local_tokenizer(model_name, rkllama.config.get_path("models")):
        tokenizer_source = "local"
    elif huggingface_path:
        tokenizer_source = "huggingface"
    else:
        tokenizer_source = "embedded"

    # Prepare response with enhanced metadata
    response = {
        "license": license_text or "Unknown",
        "modelfile": ollama_modelfile,
        "parameters": parameters_str,
        "template": template,
        "system": system_prompt,
        "name": model_name,
        "tokenizer_source": tokenizer_source,
        "modalities": modalities,
        "details": {
            "parent_model": huggingface_path or "",
            "format": model_format,
            "family": family,
            "families": families,
            "parameter_size": parameter_size,
            "quantization_level": quantization_level,
            "tokenizer_source": tokenizer_source,
        },
        "model_info": model_info,
        "size": size,
        "capabilities": capabilities,
        "modified_at": modified_at
    }
    
    # Add Hugging Face specific fields if available
    if hf_metadata:
        response["huggingface"] = {
            "repo_id": huggingface_path,
            "description": model_description[:500] if model_description else "",  # Truncate if too long
            "tags": hf_metadata.get('tags', []),
            "downloads": hf_metadata.get('downloads', 0),
            "likes": hf_metadata.get('likes', 0)
        }
    
    return jsonify(response), 200

@app.route('/api/create', methods=['POST'])
def create_model():
    data = request.get_json(force=True)
    model_name = data.get('name')
    modelfile = data.get('modelfile', '')
    
    # Remove possible namespace in model name. Ollama API allows namespace/model
    model_name = re.search(r'/(.*)', model_name).group(1) if re.search(r'/', model_name) else model_name

    if DEBUG_MODE:
        logger.debug(f"API create request data: {data}")

    if not model_name:
        return jsonify({"error": "Missing model name"}), 400
    
    model_dir = os.path.join(rkllama.config.get_path("models"), model_name)
    os.makedirs(model_dir, exist_ok=True)
    
    with open(os.path.join(model_dir, "Modelfile"), "w") as f:
        f.write(modelfile)
    
    # Parse the modelfile to extract parameters
    modelfile_lines = modelfile.strip().split('\n')
    from_line = next((line for line in modelfile_lines if line.startswith('FROM=')), None)
    huggingface_path = next((line for line in modelfile_lines if line.startswith('HUGGINGFACE_PATH=')), None)
    
    if not from_line or not huggingface_path:
        return jsonify({"error": "Invalid Modelfile: missing FROM or HUGGINGFACE_PATH"}), 400
    
    # Extract values
    from_value = from_line.split('=')[1].strip('"\'')
    huggingface_path = huggingface_path.split('=')[1].strip('"\'')
    
    # For compatibility with existing implementation
    return jsonify({"status": "success", "model": model_name}), 200

@app.route('/api/pull', methods=['POST'])
def pull_model_ollama():
    # TODO: Implement the pull model
    data = request.get_json(force=True)
    model = data.get('name',data.get('model'))
    
    if DEBUG_MODE:
        logger.debug(f"API pull request data: {data}")

    if not model:
        return jsonify({"error": "Missing model name"}), 400

    # Ollama API uses application/x-ndjson for streaming
    response_stream = pull_model()  # Call the existing function directly
    response_stream.content_type = 'application/x-ndjson'
    return response_stream

@app.route('/api/delete', methods=['DELETE'])
def delete_model_ollama():
    data = request.get_json(force=True)
    model_name = data.get('name')

    # Remove possible namespace in model name. Ollama API allows namespace/model
    model_name = re.search(r'/(.*)', model_name).group(1) if re.search(r'/', model_name) else model_name

    if DEBUG_MODE:
        logger.debug(f"API delete request data: {data}")

    if not model_name:
        return jsonify({"error": "Missing model name"}), 400

    model_path = os.path.join(rkllama.config.get_path("models"), model_name)
    if not os.path.exists(model_path):
        return jsonify({"error": f"Model directory for '{model_name}' not found"}), 404

    # Check if model is currently loaded
    if variables.worker_manager_rkllm.exists_model_loaded(model_name):   
        if DEBUG_MODE:
            logger.debug(f"Unloading model '{model_name}' before deletion")
        unload_model(model_name)

    with variables.downloads_lock:
        cancel_entry = variables.download_cancel_events.get(model_name)
        if cancel_entry:
            cancel_entry["action"] = "cancel"
            cancel_entry["event"].set()
        variables.active_downloads.pop(model_name, None)
    
    try:
        if DEBUG_MODE:
            logger.debug(f"Deleting model directory: {model_path}")
        shutil.rmtree(model_path)
        EndpointHandler.invalidate_tokenizer_cache(model_name)
        
        return jsonify({"message": f"The model has been successfully deleted!"}), 200
    except Exception as e:
        logger.error(f"Failed to delete model '{model_name}': {str(e)}")
        return jsonify({"error": f"Failed to delete model: {str(e)}"}), 500


@app.route('/api/generate', methods=['POST'])
@app.route('/v1/completions', methods=['POST'])
def generate_ollama():
    
    is_openai_request = request.path.startswith('/v1/completions')

    try:
        data = request.get_json(force=True)

        # Check if the model is GGFU to forward the request to the corresponding llama.cpp worker       
        if is_gguf_model(data.get('model')):
            return forward_request_to_llama_cpp_worker(is_openai_request,request)

        if is_openai_request:
           if DEBUG_MODE:
              logger.debug(f"API OpenAI completions request data: {data}")
           data = openai_to_ollama_generate_request(data)

        model_name = data.get('model')
        prompt = data.get('prompt')
        system = data.get('system', '')
        stream = data.get('stream', True)
        enable_thinking = data.get('enable_thinking', (data.get('think', None))) # Ollama now uses 'think' in some versions
        images = data.get('images', None)  # For multimodal image inputs
        audios = data.get('audios', None)
        if audios is None and data.get('audio') is not None:
            raw_aud = data.get('audio')
            audios = raw_aud if isinstance(raw_aud, list) else [raw_aud]
        
        # Support format options for structured JSON output
        format_spec = data.get('format')
        options = data.get('options', {})
        
        # Remove possible namespace in model name. Ollama API allows namespace/model
        model_name = re.search(r'/(.*)', model_name).group(1) if re.search(r'/', model_name) else model_name

        if DEBUG_MODE:
            logger.debug(f"API generate request data: {data}")

        if not model_name:
            return jsonify({"error": "Missing model name"}), 400

        if not prompt:
            # Ollama Unload model Standard when no prompt in generate
            variables.worker_manager_rkllm.stop_worker(model_name)
            return jsonify({"unload": True, "model" : model_name}), 200

        # Get Thinking setting from modelfile if not provided
        if enable_thinking is None:
            model_thinking_enabled = get_property_modelfile(model_name, 'ENABLE_THINKING', rkllama.config.get_path("models"))
            enable_thinking = strtobool(model_thinking_enabled) if bool(model_thinking_enabled) else False # Disabled by default

        # Get all model options (preserve raw request options to detect explicit num_ctx)
        raw_request_options = dict(options) if isinstance(options, dict) else {}
        options = get_model_full_options(model_name, rkllama.config.get_path("models"), options) 

        # Load model if needed (or reload only when auto_reload_on_ctx_change is enabled)
        if not variables.worker_manager_rkllm.exists_model_loaded(model_name):    
            _, error = load_model(model_name, request_options=options)
            if error:
                return jsonify({"error": f"Failed to load model '{model_name}': {error}"}), 500
        elif "num_ctx" in raw_request_options and strtobool(str(rkllama.config.get("model", "auto_reload_on_ctx_change", False))):
            worker = variables.worker_manager_rkllm.workers.get(model_name)
            loaded_ctx = getattr(getattr(worker, "worker_model_info", None), "num_ctx", None)
            try:
                req_ctx = int(float(raw_request_options["num_ctx"]))
            except (ValueError, TypeError):
                req_ctx = None
            if req_ctx and loaded_ctx and req_ctx != loaded_ctx:
                logger.info(f"Auto-reloading model '{model_name}' for requested num_ctx={req_ctx} (was {loaded_ctx})")
                unload_model(model_name)
                _, error = load_model(model_name, request_options=options)
                if error:
                    return jsonify({"error": f"Failed to reload model '{model_name}': {error}"}), 500

        worker = variables.worker_manager_rkllm.workers.get(model_name)
        loaded_ctx = getattr(getattr(worker, "worker_model_info", None), "num_ctx", None)
        
        # DIRECTLY use the GenerateEndpointHandler instead of the process_ollama_generate_request wrapper
        from rkllama.api.server_utils import GenerateEndpointHandler
        return GenerateEndpointHandler.handle_request(
            model_name=model_name,
            prompt=prompt,
            system=system,
            stream=stream,
            format_spec=format_spec,
            options=options,
            enable_thinking=enable_thinking,
            is_openai_request=is_openai_request,
            images=images,
            audios=audios,
            max_context_len=loaded_ctx
        )
    except Exception as e:
        if DEBUG_MODE:
            logger.exception(f"Error in generate_ollama: {str(e)}")
        return jsonify({"error": str(e)}), 500


# Also update the chat endpoint for consistency
@app.route('/api/chat', methods=['POST'])
@app.route('/v1/chat/completions', methods=['POST'])
def chat_ollama():
    
    is_openai_request = request.path.startswith('/v1/chat/completions')
        
    try:
        data = request.get_json(force=True)
        
        # Check if the model is GGFU to forward the request to the corresponding llama.cpp worker     
        if is_gguf_model(data.get('model')):
            return forward_request_to_llama_cpp_worker(is_openai_request , request)
            
        if is_openai_request:
           if DEBUG_MODE:
              logger.debug(f"API OpenAI chat request data: {data}")
           data = openai_to_ollama_chat_request(data)
        
        model_name = data.get('model')
        messages = data.get('messages', [])
        system = data.get('system', '')
        stream = data.get('stream', True)
        tools = data.get('tools', None)
        enable_thinking = data.get('enable_thinking', (data.get('think', None))) # Ollama now uses 'think' in some versions
        
        # Remove possible namespace in model name. Ollama API allows namespace/model
        model_name = re.search(r'/(.*)', model_name).group(1) if re.search(r'/', model_name) else model_name

        # Extract format parameters - can be object or string
        format_spec = data.get('format')
        options = data.get('options', {})

        if DEBUG_MODE:
            logger.debug(f"API Ollama chat request data: {data}")
        
        # Get Thinking setting from modelfile if not provided
        if enable_thinking is None:
            model_thinking_enabled = get_property_modelfile(model_name, 'ENABLE_THINKING', rkllama.config.get_path("models"))
            enable_thinking = strtobool(model_thinking_enabled) if bool(model_thinking_enabled) else False # Disabled by default

        # Get all model options (preserve raw request options to detect explicit num_ctx)
        raw_request_options = dict(options) if isinstance(options, dict) else {}
        options = get_model_full_options(model_name, rkllama.config.get_path("models"), options) 

        # Check if we're starting a new conversation
        # A new conversation is one that doesn't include any assistant messages
        is_new_conversation = not any(msg.get('role') == 'assistant' for msg in messages)
        
        # Always reset system prompt for new conversations
        if is_new_conversation:
            variables.system = ""
            if DEBUG_MODE:
                logger.debug("New conversation detected, resetting system prompt")
        
        # Extract system message from messages array if present
        system_in_messages = False
        filtered_messages = []
        
        for message in messages:
            if message.get('role') == 'system':
                system = message.get('content', '')
                system_in_messages = True
                # Don't add system message to filtered messages
            else:
                filtered_messages.append(message)
                # Check for images and audios in user messages for multimodal
                if message.get('role') == 'user':
                    if 'images' in message and message['images']:
                        data.setdefault('images', []).extend(message['images'])
                    if 'audios' in message and message['audios']:
                        data.setdefault('audios', []).extend(message['audios'])
                    elif 'audio' in message and message['audio']:
                        raw_aud = message['audio']
                        data.setdefault('audios', []).extend(raw_aud if isinstance(raw_aud, list) else [raw_aud])
        
        # Review the images and audios in messages / top-level payload
        images = data.get('images', None) or None
        audios = data.get('audios', None)
        if audios is None and data.get('audio') is not None:
            raw_aud = data.get('audio')
            audios = raw_aud if isinstance(raw_aud, list) else [raw_aud]
        audios = audios or None

        # Only use the extracted system message or explicit system parameter if provided
        if system_in_messages or system:
            variables.system = system
            messages = filtered_messages
            if DEBUG_MODE:
                logger.debug(f"Using system message: {system}")
        
        # Load model if needed (or reload only when auto_reload_on_ctx_change is enabled)
        if not variables.worker_manager_rkllm.exists_model_loaded(model_name):    
            
            if DEBUG_MODE:
                logger.debug(f"Loading model: {model_name}")
            _, error = load_model(model_name, request_options=options)
            if error:
                if DEBUG_MODE:
                    logger.error(f"Failed to load model {model_name}: {error}")
                return jsonify({"error": f"Failed to load model '{model_name}': {error}"}), 500
            if DEBUG_MODE:
                logger.debug(f"Model {model_name} loaded successfully")
        elif "num_ctx" in raw_request_options and strtobool(str(rkllama.config.get("model", "auto_reload_on_ctx_change", False))):
            worker = variables.worker_manager_rkllm.workers.get(model_name)
            loaded_ctx = getattr(getattr(worker, "worker_model_info", None), "num_ctx", None)
            try:
                req_ctx = int(float(raw_request_options["num_ctx"]))
            except (ValueError, TypeError):
                req_ctx = None
            if req_ctx and loaded_ctx and req_ctx != loaded_ctx:
                logger.info(f"Auto-reloading model '{model_name}' for requested num_ctx={req_ctx} (was {loaded_ctx})")
                unload_model(model_name)
                _, error = load_model(model_name, request_options=options)
                if error:
                    return jsonify({"error": f"Failed to reload model '{model_name}': {error}"}), 500

        worker = variables.worker_manager_rkllm.workers.get(model_name)
        loaded_ctx = getattr(getattr(worker, "worker_model_info", None), "num_ctx", None)
                
        # Process the request
        from rkllama.api.server_utils import ChatEndpointHandler
        return ChatEndpointHandler.handle_request(
              model_name=model_name,
              messages=messages,
              system=system,
              stream=stream,
              format_spec=format_spec,
              options=options,
              tools=tools,
              enable_thinking=enable_thinking,
              is_openai_request=is_openai_request,
              images=images,
              audios=audios,
              max_context_len=loaded_ctx)

    except Exception as e:
        logger.exception("Error in chat_ollama")
        return jsonify({"error": str(e)}), 500


# Only include debug endpoint if in debug mode
if DEBUG_MODE:
    @app.route('/api/debug', methods=['POST'])
    def debug_streaming():
        """Endpoint to diagnose streaming issues"""
        data = request.get_json(force=True)
        stream_data = data.get('stream_data', '')
        
        issues = check_response_format(stream_data)
        
        if issues:
            return jsonify({
                "status": "error",
                "issues": issues,
                "recommendation": "Check server_utils.py implementation of streaming"
            }), 200
        else:
            return jsonify({
                "status": "ok",
                "message": "No issues found in the response format"
            }), 200

@app.route('/api/embeddings', methods=['POST'])
@app.route('/api/embed', methods=['POST'])
@app.route('/v1/embeddings', methods=['POST'])
def embeddings_ollama():
    
    is_openai_request = request.path.startswith('/v1/embeddings')

    try:
        data = request.get_json(force=True)

        # Check if the model is GGFU to forward the request to the corresponding llama.cpp worker       
        if is_gguf_model(data.get('model')):
            return forward_request_to_llama_cpp_worker(is_openai_request,request)
        
        if is_openai_request:
           if DEBUG_MODE:
              logger.debug(f"API OpenAI embedding request data: {data}")
              # Parameter from OpenAI "encoding_format" not supported in Ollama
        
        model_name = data.get('model')
        input_text = data.get('input', data.get('prompt', None)) # Include legacy deprecated api/embedding with prompt
        truncate = data.get('truncate', True)
        keep_alive = data.get('keep_alive', False)
        options = data.get('options', {})
        
        # Remove possible namespace in model name. Ollama API allows namespace/model
        model_name = re.search(r'/(.*)', model_name).group(1) if re.search(r'/', model_name) else model_name

        if DEBUG_MODE:
            logger.debug(f"API embedding request data: {data}")

        if not model_name:
            return jsonify({"error": "Missing model name"}), 400

        if not input_text:
            return jsonify({"error": "Missing input"}), 400

        # Get all model options
        options = get_model_full_options(model_name, rkllama.config.get_path("models"), options) 

        # Load model if needed
        if not variables.worker_manager_rkllm.exists_model_loaded(model_name):    
            _, error = load_model(model_name, request_options=options)
            if error:
                return jsonify({"error": f"Failed to load model '{model_name}': {error}"}), 500
        
        # DIRECTLY use the EmbedEndpointHandler instead of the process_ollama_generate_request wrapper
        from rkllama.api.server_utils import EmbedEndpointHandler
        return EmbedEndpointHandler.handle_request(
            model_name=model_name,
            input_text=input_text,
            truncate=truncate,
            keep_alive=keep_alive,
            options=options,
            is_openai_request=is_openai_request
        )
    except Exception as e:
        if DEBUG_MODE:
            logger.exception(f"Error in embeddings_ollama: {str(e)}")
        return jsonify({"error": str(e)}), 500


# Version endpoint for Ollama API compatibility
@app.route('/api/version', methods=['GET'])
def ollama_version():
    """Return a dummy version to be compatible with Ollama clients"""
    return jsonify({
        "version": "0.0.74"
    }), 200


@app.route('/v1/images/generations', methods=['POST'])
def generate_image_openai():
    
    try:
        data = request.get_json(force=True)
        
        # Supported OpenAI parameters by RKNN
        prompt = data.get('prompt')
        model_name = data.get('model', None)
        size = data.get('size', "512x512")        
        stream = data.get('stream', False)
        output_format = data.get('output_format', 'png')
        num_images = data.get('n', 1)
        response_format = data.get('response_format', 'b64_json')

        # Non supported OpenAI parameters by RKNN
        background = data.get('background', None)
        moderation = data.get('moderation', None)
        output_compression = data.get('output_compression', None)
        partial_images = data.get('partial_images', None)
        quality = data.get('quality', None)
        style = data.get('style', None)
        user = data.get('user', None)

        # Not OpenAI parameters, but used by rkllama
        seed = data.get('seed', random.randint(1, 99))
        num_inference_steps = data.get('num_inference_steps', 4)
        guidance_scale = data.get('guidance_scale', 7.5)
        
        
        # Remove possible namespace in model name. Ollama API allows namespace/model
        model_name = re.search(r'/(.*)', model_name).group(1) if re.search(r'/', model_name) else model_name

        
        if DEBUG_MODE:
            logger.debug(f"API OpenAI Generate Image request data: {data}")

        
        # All the model doesnt fit in RKNN memory. GO with regular process flow
        # Load model if needed
        #if not variables.worker_manager_rkllm.exists_model_loaded(model_name):    
        #    _, error = load_model(model_name, request_options=None)
        #    if error:
        #        return jsonify({"error": f"Failed to load model '{model_name}': {error}"}), 500
            
        # Process the request
        from rkllama.api.server_utils import GenerateImageEndpointHandler
        return GenerateImageEndpointHandler.handle_request(
              model_name=model_name,
              prompt=prompt,
              stream=stream,
              size=size,
              response_format=response_format,
              output_format=output_format,
              num_images=num_images,
              seed=seed,
              num_inference_steps=num_inference_steps,
              guidance_scale=guidance_scale)

    except Exception as e:
        logger.exception("Error in generate_image_openai")
        return jsonify({"error": str(e)}), 500


# Default route
@app.route('/files/<model_name>/images/<file_name>', methods=['GET'])
def get_generated_image(model_name, file_name):
    
    # Get the model directory
    model_dir = os.path.join(rkllama.config.get_path("models"), model_name)

    # Get the file path
    file_path = f"{model_dir}/images/{file_name}"

    # Return File as attachment
    return send_file(file_path, as_attachment=True)


@app.route('/v1/audio/speech', methods=['POST'])
def generate_speech_openai():
    
    try:
        data = request.get_json(force=True)
        
        # Supported OpenAI parameters by RKNN
        input = data.get('input')
        model_name = data.get('model', None)
        voice = data.get('voice', None)        
        response_format = data.get('response_format', 'mp3')
        stream_format = data.get('stream_format', 'audio')
        speed = data.get('speed', None)
        
        # Non supported OpenAI parameters
        instructions = data.get('instructions', None)

        # Remove possible namespace in model name. Ollama API allows namespace/model
        model_name = re.search(r'/(.*)', model_name).group(1) if re.search(r'/', model_name) else model_name

        if DEBUG_MODE:
            logger.debug(f"API OpenAI Generate Speech request data: {data}")


        # Load model if needed
        if not variables.worker_manager_rkllm.exists_model_loaded(model_name):    
            _, error = load_model(model_name, request_options=None)
            if error:
                return jsonify({"error": f"Failed to load model '{model_name}': {error}"}), 500
        
        # Process the request
        from rkllama.api.server_utils import GenerateSpeechEndpointHandler
        return GenerateSpeechEndpointHandler.handle_request(
              model_name=model_name,
              input=input,
              voice=voice,
              response_format=response_format,
              stream_format=stream_format,
              speed=speed)

    except Exception as e:
        logger.exception("Error in generate_speech_openai")
        return jsonify({"error": str(e)}), 500


@app.route('/v1/audio/transcriptions', methods=['POST'])
def generate_transcriptions_openai():
    
    try:
        form = request.form

        # CHeck the file uploaded file
        if "file" not in request.files:
            return jsonify({"error": "file field missing"}), 400
        
        # Supported OpenAI parameters by RKNN
        file = request.files["file"]
        model_name = form.get('model', None)
        language = form.get('language', None)        
        response_format = form.get('response_format', 'text')
        stream = form.get('stream', False)
        
        # Non supported OpenAI parameters 
        chunking_strategy = form.get('chunking_strategy', None)
        known_speaker_names = form.get('known_speaker_names', None)
        known_speaker_references = form.get('known_speaker_references', None)
        prompt = form.get('prompt', None)
        temperature = form.get('temperature', None)
        timestamp_granularities = form.get('timestamp_granularities', None)

        # Remove possible namespace in model name. Ollama API allows namespace/model
        model_name = re.search(r'/(.*)', model_name).group(1) if re.search(r'/', model_name) else model_name

        # Format bool values
        stream = strtobool(stream) if bool(stream) else False # Disabled by default

        # Change the type of the input file to bytes
        file = file.read()

        if DEBUG_MODE:
            logger.debug(f"API OpenAI Generate Transcription request data: {form}")

        # Load model if needed
        if not variables.worker_manager_rkllm.exists_model_loaded(model_name):    
            _, error = load_model(model_name, request_options=None)
            if error:
                return jsonify({"error": f"Failed to load model '{model_name}': {error}"}), 500
            
        # Process the request
        from rkllama.api.server_utils import GenerateTranscriptionsEndpointHandler
        return GenerateTranscriptionsEndpointHandler.handle_request(
              model_name=model_name,
              file=file,
              language=language,
              response_format=response_format,
              stream=stream)

    except Exception as e:
        logger.exception("Error in generate_transcriptions_openai")
        return jsonify({"error": str(e)}), 500


@app.route('/v1/audio/translations', methods=['POST'])
def generate_translations_openai():
    
    try:
        form = request.form

        # CHeck the file uploaded file
        if "file" not in request.files:
            return jsonify({"error": "file field missing"}), 400
        
        # Supported OpenAI parameters by RKNN
        file = request.files["file"]
        model_name = form.get('model', None)
        language = form.get('language', None)        
        response_format = form.get('response_format', 'text')
        
        # Non supported OpenAI parameters 
        prompt = form.get('prompt', None)
        temperature = form.get('temperature', None)
        
        # Remove possible namespace in model name. Ollama API allows namespace/model
        model_name = re.search(r'/(.*)', model_name).group(1) if re.search(r'/', model_name) else model_name

        if DEBUG_MODE:
            logger.debug(f"API OpenAI Generate Transcription request data: {form}")

        # Load model if needed
        if not variables.worker_manager_rkllm.exists_model_loaded(model_name):    
            _, error = load_model(model_name, request_options=None)
            if error:
                return jsonify({"error": f"Failed to load model '{model_name}': {error}"}), 500
            
        # Process the request
        from rkllama.api.server_utils import GenerateTranslationsEndpointHandler
        return GenerateTranslationsEndpointHandler.handle_request(
              model_name=model_name,
              file=file,
              language=language,
              response_format=response_format)

    except Exception as e:
        logger.exception("Error in generate_translations_openai")
        return jsonify({"error": str(e)}), 500



# Route GGUF models for llama.cpp worker
def forward_request_to_llama_cpp_worker(is_openai_request,request):
    """
    Route to llama.cpp worker for inference for GGUF models

    Args:
        is_openai_request (bol):
        request (dic): Original request to forward
    """

    # Check if llama.cpp directory exists defined
    if not rkllama.config.get_path("llamacpp"):
        logger.exception("llama-server bin directory not exists defined")
        return jsonify({"error": "Missing llama-server. Must set with the flag --llamacpp when start the rkllama_server"}), 404
    
    # Get the data of the request
    data = request.get_json(force=True)
    model_name = data.get('model')
    stream = data.get("stream", False)
    final_request_path = request.path

    # CHeck if unload request
    if final_request_path == "/api/generate":
        prompt = data.get("prompt", None)
        if model_name and not prompt:
            # Ollama Unload model Standard when no prompt in generate
            variables.worker_manager_rkllm.stop_worker(model_name)
            return jsonify({"unload": True, "model" : model_name}), 200
 
    raw_options = data.get("options") if isinstance(data.get("options"), dict) else {}

    # Llama.cpp require OpenAI format. CHeck if original request came from Ollama format to transformt it
    if not is_openai_request:
        if DEBUG_MODE:
            logger.debug(f"API Ollama received with request data: {data}\nChanging to OpenAI format to llama.cpp")
        data = ollama_to_openai_chat(data)

        # Replace the Ollama path request for OpenAI Endpoints
        if final_request_path == "/api/generate":
            final_request_path = "/v1/completions"
        elif final_request_path in ("/api/embeddings", "/api/embed"):
            final_request_path = "/v1/embeddings"
        else:       
            final_request_path =  "/v1/chat/completions"

    # Load model if needed (passing request options so --ctx-size uses requested num_ctx)
    if not variables.worker_manager_rkllm.exists_model_loaded(model_name):    
        _, error = load_model(model_name, request_options=raw_options or None)
        if error:
            return jsonify({"error": f"Failed to load model '{model_name}': {error}"}), 500
            
    # Set the real gguf model name for llama.cpp
    gguf_full_path = Path(get_gguf_model_path(model_name))
    data['model'] =  gguf_full_path.name

    # Make the request for llama.cpp
    proxy_route_url = f"http://localhost:{variables.worker_manager_rkllm.workers[model_name].worker_model_info.llama_cpp_port}{final_request_path}"
    logger.debug(f"Routing request to llama.cpp whith this URL: {proxy_route_url} with this data:\n{data}")

    try:
        # Set the header for the llama-server call
        headers = {
            "Authorization": f"Bearer NOT_IN_USE",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
     
        # CHeck if strem required
        if stream:

            def generate():
            
                try:
                    # Make the call to the llama-server with stream enable
                    with requests.post(
                        proxy_route_url,
                        json=data,
                        headers=headers,
                        timeout=120,
                        stream=stream
                    ) as response:

                        # Check for error codes
                        try:
                            response.raise_for_status()
                        except requests.HTTPError as e:
                            error = f"OpenAI API error for model'{model_name}': {str(e)}"
                            logger.error(error)
                            return jsonify({"error": error}), 500
                            
                        
                        # Create a converter to Ollama (if needed)
                        converter = OpenAIToOllamaStreamConverter()

                        # Loop over the chunks returned by llama.cpp
                        for line in response.iter_lines():
                            # Decode the bytes line 
                            line = line.decode("utf-8")
                        
                            if not is_openai_request: # Ollama
                                for chunk in converter.process_line(line):
                                    yield json.dumps(chunk) + "\n"
                            else: # OpenAI
                                # Return the chunk to the client of the request
                                yield f"{line}\n"
                except Exception as e:
                    # Log the error
                    logger.error(f"Streaming error: {e}", exc_info=True)
                    # Send a JSON error message instead of breaking the stream
                    yield json.dumps({
                        "error": {
                            "code": "INTERNAL_ERROR",
                            "message": str(e)
                        }
                    }) + "\n"    

            logger.debug("Making the streaming call to llama-server...")
            return Response(stream_with_context(generate()), mimetype="text/event-stream") # OpenAI

        else:
            # Not stream response
   
            # Make the call to llama-server
            with requests.post(
                    proxy_route_url,
                    json=data,
                    headers=headers,
                    timeout=120,
                    stream=stream
                ) as response:
                
                content = response.content
                content = content.decode("utf-8")
                content = json.loads(content)
                if not is_openai_request: #ollama
                    content = openai_to_ollama_response(content)
                
                # Return the complete response 
                return content, response.status_code

    except Exception as e:
        logger.error(f"Error routing to llama-server: {e}")
        return jsonify({"error": str(e)}), 500


# Default route
@app.route('/', methods=['GET'])
def default_route():
    return jsonify({
        "message": "Welcome to RKLLama with Ollama API compatibility!",
        "github": "https://github.com/notpunhnox/rkllama"
    }), 200

# NPU status helper functions
def get_npu_load():
    try:
        # Try debugfs first
        if os.path.exists("/sys/kernel/debug/rknpu/load"):
            with open("/sys/kernel/debug/rknpu/load", "r") as f:
                content = f.read().strip()
            # Content example: "NPU load: Core0: 10%, Core1: 0%, Core2: 0%"
            cores = {}
            import re
            matches = re.findall(r"Core(\d):\s*(\d+)%", content)
            if matches:
                for core_idx, val in matches:
                    cores[f"core{core_idx}"] = int(val)
                return cores
    except Exception as e:
        logger.warning(f"Failed to read NPU load from debugfs: {str(e)}")

    # Fallback to devfreq NPU load
    try:
        if os.path.exists("/sys/class/devfreq/fdab0000.npu/load"):
            with open("/sys/class/devfreq/fdab0000.npu/load", "r") as f:
                content = f.read().strip()
            # Content example: "100@1000000000Hz"
            parts = content.split('@')
            if parts:
                val = int(parts[0].strip())
                return {"core0": val, "core1": val, "core2": val}
    except Exception as e:
        logger.warning(f"Failed to read NPU load from devfreq: {str(e)}")

    return None

def get_npu_freq():
    try:
        if os.path.exists("/sys/class/devfreq/fdab0000.npu/cur_freq"):
            with open("/sys/class/devfreq/fdab0000.npu/cur_freq", "r") as f:
                return int(f.read().strip())
    except Exception as e:
        logger.warning(f"Failed to read NPU frequency: {str(e)}")
    return None

def get_npu_temp():
    """Read NPU (or fallback SoC) temperature in Celsius from thermal sysfs."""
    fallback_temp = None
    thermal_root = "/sys/class/thermal"
    if not os.path.isdir(thermal_root):
        return None
    try:
        for entry in sorted(os.listdir(thermal_root)):
            if not entry.startswith("thermal_zone"):
                continue
            zone_dir = os.path.join(thermal_root, entry)
            type_path = os.path.join(zone_dir, "type")
            temp_path = os.path.join(zone_dir, "temp")
            if not (os.path.exists(type_path) and os.path.exists(temp_path)):
                continue
            with open(type_path, "r") as tf:
                zone_type = tf.read().strip().lower()
            with open(temp_path, "r") as vf:
                millideg = int(vf.read().strip())
            temp_c = round(millideg / 1000.0, 1)
            if "npu" in zone_type:
                return temp_c
            if "soc" in zone_type and fallback_temp is None:
                fallback_temp = temp_c
    except Exception as e:
        logger.warning(f"Failed to read thermal zone: {str(e)}")
    return fallback_temp

@app.route('/api/npu/status', methods=['GET'])
def npu_status():
    load = get_npu_load()
    freq = get_npu_freq()
    temp_c = get_npu_temp()
    governor = "unknown"
    try:
        if os.path.exists("/sys/class/devfreq/fdab0000.npu/governor"):
            with open("/sys/class/devfreq/fdab0000.npu/governor", "r") as f:
                governor = f.read().strip()
    except Exception:
        pass

    ram_stats = None
    try:
        mem = psutil.virtual_memory()
        ram_stats = {
            "total": mem.total,
            "used": mem.used,
            "percent": mem.percent
        }
    except Exception as e:
        logger.warning(f"Failed to read RAM usage: {str(e)}")

    platform = rkllama.config.get("platform", "processor", "unknown") or "unknown"

    return jsonify({
        "supported": load is not None,
        "load": load or {"core0": 0, "core1": 0, "core2": 0},
        "frequency_hz": freq or 0,
        "governor": governor,
        "temperature_c": temp_c,
        "platform": str(platform).upper(),
        "ram": ram_stats
    }), 200


# Launch function
def main():
    # Define the arguments for the launch function
    parser = argparse.ArgumentParser(description="RKLLM server initialization with configurable options.")
    parser.add_argument('--processor', type=str, help="Processor: rk3588/rk3576.")
    parser.add_argument('--port', type=str, help="Port for the server")
    parser.add_argument('--debug', action='store_true', help="Enable debug mode")
    parser.add_argument('--models', type=str, help="Path where models will be loaded from")
    parser.add_argument('--model', type=str, help="Preload this model on startup")
    parser.add_argument('--llamacpp', type=str, help="Path where llama-server executable exists")
    args = parser.parse_args()

    # Load arguments into the config
    rkllama.config.load_args(args)

    # Validate directories for running
    rkllama.config.validate()
    
    # Set debug mode if specified in config - using the improved method
    global DEBUG_MODE
    DEBUG_MODE = rkllama.config.is_debug_mode()
    if DEBUG_MODE:
        logger.setLevel(logging.DEBUG)
        print_color("Debug mode enabled", "yellow")
        rkllama.config.display()
        os.environ["RKLLAMA_DEBUG"] = "1"  # Explicitly set for subprocess consistency
    
    # Get port from config
    port = rkllama.config.get("server", "port", "8080")

    # Check the processor
    processor = rkllama.config.get("platform", "processor", None)
    if not processor:
        print_color("Error: processor not configured", "red")
        sys.exit(1)
    else:
        if processor not in ["rk3588", "rk3576"]:
            print_color("Error: Invalid processor. Please enter rk3588 or rk3576.", "red")
            sys.exit(1)
        if os.getuid() == 0:
            print_color(f"Setting the frequency for the {processor} platform...", "cyan")
            library_path = importlib.resources.files("rkllama.lib") / f"fix_freq_{processor}.sh"
            #library_path = os.path.join(rkllama.config.get_path("lib"), f"fix_freq_{processor}.sh")

            # Pass debug flag as parameter to the shell script
            debug_param = "1" if DEBUG_MODE else "0"
            command = f"bash {library_path} {debug_param}"
            subprocess.run(command, shell=True)

    # Set the resource limits
    if os.getuid() == 0:
        resource.setrlimit(resource.RLIMIT_NOFILE, (102400, 102400))

    # Start the API server with the chosen port
    print_color(f"Start the API at http://localhost:{port}", "blue")

    # Determine default model to preload on startup
    default_model = rkllama.config.get("model", "default", "").strip()
    if not default_model:
        models_dir = rkllama.config.get_path("models")
        if os.path.exists(models_dir):
            try:
                subdirs = [
                    d for d in os.listdir(models_dir)
                    if not d.startswith(".") and os.path.isdir(os.path.join(models_dir, d))
                ]
                for subdir in sorted(subdirs):
                    subdir_path = os.path.join(models_dir, subdir)
                    if any(f.endswith(".rkllm") or f.endswith(".gguf") for f in os.listdir(subdir_path)):
                        default_model = subdir
                        break
            except Exception as e:
                logger.warning(f"Failed to scan models directory for preloading: {str(e)}")

    if default_model:
        def preload_model_worker(model_name):
            # Wait 1.0s to allow Flask to bind port
            time.sleep(1.0)
            print_color(f"Preloading model '{model_name}' on startup...", "cyan")
            try:
                _, err = load_model(model_name, loaded_by="startup")
                if err:
                    print_color(f"Error preloading model '{model_name}': {err}", "yellow")
                else:
                    print_color(f"Successfully preloaded model '{model_name}' into NPU", "green")
            except Exception as e:
                print_color(f"Exception while preloading model '{model_name}': {str(e)}", "red")

        preload_thread = threading.Thread(target=preload_model_worker, args=(default_model,), daemon=True)
        preload_thread.start()

    # Set Flask debug mode to match our debug flag
    flask_debug = rkllama.config.is_debug_mode()
    app.run(host=rkllama.config.get("server", "host", "0.0.0.0"), port=int(port), threaded=True, debug=flask_debug)

if __name__ == "__main__":
    main()
