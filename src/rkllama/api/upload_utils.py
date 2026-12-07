import hashlib
import json
import logging
import os
import re
import shutil
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("rkllama.upload_utils")

UPLOADS_DIR_NAME = ".uploads"
DEFAULT_CHUNK_SIZE = 16 * 1024 * 1024  # 16 MB
DISK_RESERVE_BYTES = 100 * 1024 * 1024  # 100 MB safety buffer
STREAM_READ_SIZE = 1024 * 1024  # 1 MB streaming buffer

MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
UPLOAD_ID_RE = re.compile(r"^[a-f0-9]{32}$")

ALLOWED_WEIGHT_EXTS = frozenset({".rkllm", ".gguf"})
ALLOWED_ENCODER_EXTS = frozenset({".rknn"})
ALLOWED_COMPANION_EXTS = frozenset({".rknn", ".gguf"})
ALLOWED_COMPANION_NAMES = frozenset({"config.ini"})

ALLOWED_TOKENIZER_FILES = frozenset(
    {
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "special_tokens_map.json",
        "tokenizer.model",
        "vocab.json",
        "merges.txt",
        "added_tokens.json",
        "spiece.model",
        "sentencepiece.bpe.model",
        "tiktoken.model",
        "config.json",
        "generation_config.json",
    }
)

VOCAB_INDICATOR_FILES = frozenset(
    {
        "tokenizer.json",
        "tokenizer.model",
        "vocab.json",
        "spiece.model",
        "sentencepiece.bpe.model",
        "tiktoken.model",
    }
)

VALID_ROLES = frozenset({"weight", "encoder", "companion", "tokenizer", "modelfile"})

_session_locks_guard = threading.Lock()
_session_locks: Dict[str, threading.Lock] = {}


class UploadError(Exception):
    """Base exception for model upload errors with an associated HTTP status code."""

    status_code = 400

    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        if status_code is not None:
            self.status_code = status_code


class UploadValidationError(UploadError):
    status_code = 400


class UploadNotFoundError(UploadError):
    status_code = 404


class UploadConflictError(UploadError):
    status_code = 409


class InsufficientStorageError(UploadError):
    status_code = 507


def _get_session_lock(upload_id: str) -> threading.Lock:
    with _session_locks_guard:
        lock = _session_locks.get(upload_id)
        if lock is None:
            lock = threading.Lock()
            _session_locks[upload_id] = lock
        return lock


def _release_session_lock(upload_id: str) -> None:
    with _session_locks_guard:
        _session_locks.pop(upload_id, None)


def _uploads_root(models_dir: str) -> str:
    return os.path.join(models_dir, UPLOADS_DIR_NAME)


def _validate_upload_id(upload_id: str) -> str:
    if not isinstance(upload_id, str) or not UPLOAD_ID_RE.match(upload_id):
        raise UploadValidationError("Invalid upload session ID.")
    return upload_id


def _session_dir(models_dir: str, upload_id: str) -> str:
    _validate_upload_id(upload_id)
    return os.path.join(_uploads_root(models_dir), upload_id)


def _session_meta_path(models_dir: str, upload_id: str) -> str:
    return os.path.join(_session_dir(models_dir, upload_id), "session.json")


def _write_json_atomic(path: str, data: Dict[str, Any]) -> None:
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp_path, path)


def _read_session_unlocked(models_dir: str, upload_id: str) -> Dict[str, Any]:
    meta_path = _session_meta_path(models_dir, upload_id)
    if not os.path.isfile(meta_path):
        raise UploadNotFoundError(f"Upload session '{upload_id}' not found.")
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("Session metadata is not a JSON object")
        return data
    except UploadError:
        raise
    except Exception as exc:
        raise UploadNotFoundError(f"Upload session '{upload_id}' metadata is unreadable: {exc}")


def validate_model_name(name: str, models_dir: str) -> str:
    """Validate and return a safe model directory name strictly contained in models_dir."""
    if not isinstance(name, str):
        raise UploadValidationError("Model name must be a string.")
    cleaned = name.strip()
    if not cleaned:
        raise UploadValidationError("Model name is required.")
    if ".." in cleaned or "/" in cleaned or "\\" in cleaned or "\x00" in cleaned:
        raise UploadValidationError(
            "Invalid model name: path separators and '..' are not allowed."
        )
    if not MODEL_NAME_RE.match(cleaned):
        raise UploadValidationError(
            "Invalid model name. Use letters, digits, '.', '_', '-', or ':' (starting with a letter or digit)."
        )

    base_real = os.path.realpath(models_dir)
    target_real = os.path.realpath(os.path.join(base_real, cleaned))
    if not (target_real == base_real or target_real.startswith(base_real + os.sep)):
        raise UploadValidationError("Invalid model name: resolves outside models directory.")
    if target_real == base_real:
        raise UploadValidationError("Invalid model name.")
    return cleaned


def validate_upload_file(filename: str, role: str) -> Tuple[str, str]:
    """Validate filename and role; return (sanitized_filename, normalized_role)."""
    if not isinstance(role, str) or role.strip().lower() not in VALID_ROLES:
        raise UploadValidationError(
            f"Invalid file role '{role}'. Allowed roles: {', '.join(sorted(VALID_ROLES))}."
        )
    norm_role = role.strip().lower()

    if not isinstance(filename, str) or not filename.strip():
        raise UploadValidationError("Filename is required.")
    cleaned = filename.strip()
    if "/" in cleaned or "\\" in cleaned or ".." in cleaned or "\x00" in cleaned or cleaned.startswith("."):
        raise UploadValidationError(
            f"Invalid filename '{filename}': path separators, '..', and hidden names are not allowed."
        )

    lower = cleaned.lower()
    _, ext = os.path.splitext(lower)

    if norm_role == "weight":
        if ext not in ALLOWED_WEIGHT_EXTS:
            raise UploadValidationError(
                f"Unsupported model weight file '{cleaned}'. Expected .rkllm or .gguf."
            )
    elif norm_role == "encoder":
        if ext not in ALLOWED_ENCODER_EXTS:
            raise UploadValidationError(
                f"Unsupported vision encoder file '{cleaned}'. Expected .rknn."
            )
    elif norm_role == "companion":
        if ext not in ALLOWED_COMPANION_EXTS and lower not in ALLOWED_COMPANION_NAMES:
            raise UploadValidationError(
                f"Unsupported companion file '{cleaned}'. Expected .rknn, .gguf, or config.ini."
            )
        if lower == "config.ini":
            cleaned = "config.ini"
    elif norm_role == "tokenizer":
        if cleaned not in ALLOWED_TOKENIZER_FILES:
            raise UploadValidationError(
                f"Unsupported tokenizer file '{cleaned}'. Allowed files: {', '.join(sorted(ALLOWED_TOKENIZER_FILES))}."
            )
    elif norm_role == "modelfile":
        if cleaned != "Modelfile":
            raise UploadValidationError("Custom Modelfile must be named 'Modelfile'.")

    return cleaned, norm_role


def model_has_completed_weights(models_dir: str, model_name: str) -> bool:
    """Return True if models/<model_name> already contains a .rkllm or .gguf file."""
    model_dir = os.path.join(models_dir, model_name)
    if not os.path.isdir(model_dir):
        return False
    try:
        for fname in os.listdir(model_dir):
            if fname.lower().endswith((".rkllm", ".gguf")):
                return True
    except OSError:
        return False
    return False


def check_disk_space(models_dir: str, required_bytes: int, reserve_bytes: int = DISK_RESERVE_BYTES) -> None:
    """Verify sufficient free disk space is available on the models_dir filesystem."""
    os.makedirs(models_dir, exist_ok=True)
    usage = shutil.disk_usage(models_dir)
    needed = max(0, int(required_bytes)) + max(0, int(reserve_bytes))
    if usage.free < needed:
        free_mb = usage.free / (1024 * 1024)
        req_mb = required_bytes / (1024 * 1024)
        raise InsufficientStorageError(
            f"Insufficient disk space: upload requires {req_mb:.1f} MB (+100 MB reserve), "
            f"but only {free_mb:.1f} MB is free."
        )


def _part_filename_for_file_id(file_id: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", file_id)
    return f"{safe}.part"


def _compute_session_progress(session: Dict[str, Any]) -> Tuple[int, int, int]:
    total = 0
    received = 0
    for fentry in session.get("files", {}).values():
        total += int(fentry.get("size", 0))
        received += int(fentry.get("received_bytes", 0))
    progress = min(100, int((received / total) * 100)) if total > 0 else 100
    return received, total, progress


def _public_session_view(session: Dict[str, Any]) -> Dict[str, Any]:
    received, total, progress = _compute_session_progress(session)
    files_view = {}
    for fid, info in session.get("files", {}).items():
        files_view[fid] = {
            "file_id": fid,
            "filename": info["filename"],
            "role": info["role"],
            "size": info["size"],
            "received_bytes": info["received_bytes"],
            "sha256": info.get("sha256") or None,
        }
    return {
        "upload_id": session["upload_id"],
        "model_name": session["model_name"],
        "status": session["status"],
        "chunk_size": session["chunk_size"],
        "huggingface_path": session.get("huggingface_path", ""),
        "copy_tokenizer_from": session.get("copy_tokenizer_from", ""),
        "overwrite": bool(session.get("overwrite", False)),
        "uploaded_bytes": received,
        "total_bytes": total,
        "progress": progress,
        "files": files_view,
        "created_at": session.get("created_at"),
        "updated_at": session.get("updated_at"),
    }


def init_upload_session(
    models_dir: str,
    model_name: str,
    files: List[Dict[str, Any]],
    huggingface_path: str = "",
    copy_tokenizer_from: str = "",
    overwrite: bool = False,
    modelfile_options: Optional[Dict[str, Any]] = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> Dict[str, Any]:
    """Validate inputs, check disk space, create a staging directory, and persist session.json."""
    clean_model_name = validate_model_name(model_name, models_dir)

    if not overwrite and model_has_completed_weights(models_dir, clean_model_name):
        raise UploadConflictError(
            f"Model '{clean_model_name}' already exists. Set overwrite=true to replace it."
        )

    clean_hf = (huggingface_path or "").strip()
    clean_copy_from = (copy_tokenizer_from or "").strip()
    if clean_copy_from:
        clean_copy_from = validate_model_name(clean_copy_from, models_dir)
        src_tok_dir = os.path.join(models_dir, clean_copy_from, "tokenizer")
        if not os.path.isdir(src_tok_dir) or not (set(os.listdir(src_tok_dir)) & VOCAB_INDICATOR_FILES):
            raise UploadValidationError(
                f"Source model '{clean_copy_from}' does not have a local tokenizer/ directory."
            )

    if not isinstance(files, list) or len(files) == 0:
        raise UploadValidationError("At least one file (primary .rkllm or .gguf weight) must be declared.")

    parsed_files: Dict[str, Dict[str, Any]] = {}
    weight_count = 0
    total_size = 0

    for item in files:
        if not isinstance(item, dict):
            raise UploadValidationError("Each file descriptor must be a JSON object.")
        filename, role = validate_upload_file(item.get("filename", ""), item.get("role", ""))
        try:
            size = int(item.get("size", -1))
        except (TypeError, ValueError):
            raise UploadValidationError(f"Invalid size for file '{filename}'.")
        if size < 0 or (role == "weight" and size == 0):
            raise UploadValidationError(f"Invalid size ({size}) for file '{filename}'.")

        sha256_val = item.get("sha256")
        if sha256_val is not None:
            sha256_val = str(sha256_val).strip().lower()
            if sha256_val and not re.match(r"^[a-f0-9]{64}$", sha256_val):
                raise UploadValidationError(f"Invalid sha256 digest for file '{filename}'.")

        file_id = f"{role}:{filename}"
        if file_id in parsed_files:
            raise UploadValidationError(f"Duplicate file declared: '{filename}' ({role}).")

        if role == "weight":
            weight_count += 1

        parsed_files[file_id] = {
            "file_id": file_id,
            "filename": filename,
            "role": role,
            "size": size,
            "received_bytes": 0,
            "sha256": sha256_val or "",
            "part_name": _part_filename_for_file_id(file_id),
        }
        total_size += size

    if weight_count != 1:
        raise UploadValidationError(
            "Exactly one primary model weight file (role='weight', .rkllm or .gguf) is required."
        )

    check_disk_space(models_dir, total_size)

    upload_id = uuid.uuid4().hex
    stage_dir = _session_dir(models_dir, upload_id)
    os.makedirs(stage_dir, exist_ok=True)

    now = time.time()
    session = {
        "upload_id": upload_id,
        "model_name": clean_model_name,
        "status": "uploading",
        "chunk_size": max(1024 * 1024, int(chunk_size or DEFAULT_CHUNK_SIZE)),
        "huggingface_path": clean_hf,
        "copy_tokenizer_from": clean_copy_from,
        "overwrite": bool(overwrite),
        "modelfile_options": dict(modelfile_options or {}),
        "files": parsed_files,
        "created_at": now,
        "updated_at": now,
    }
    _write_json_atomic(_session_meta_path(models_dir, upload_id), session)
    logger.info(
        "Initialized upload session %s for model '%s' (%d files, %d bytes)",
        upload_id,
        clean_model_name,
        len(parsed_files),
        total_size,
    )
    return _public_session_view(session)


def write_upload_chunk(
    models_dir: str,
    upload_id: str,
    file_id: str,
    offset: int,
    stream: Any,
    content_length: Optional[int] = None,
) -> Dict[str, Any]:
    """Stream a binary chunk directly to disk at offset without buffering the full payload in RAM."""
    _validate_upload_id(upload_id)
    try:
        offset_int = int(offset)
    except (TypeError, ValueError):
        raise UploadValidationError("Query parameter 'offset' must be a non-negative integer.")
    if offset_int < 0:
        raise UploadValidationError("Offset must be >= 0.")

    lock = _get_session_lock(upload_id)
    with lock:
        session = _read_session_unlocked(models_dir, upload_id)
        if session.get("status") != "uploading":
            raise UploadConflictError(f"Upload session '{upload_id}' is not active (status={session.get('status')}).")

        file_entry = session["files"].get(file_id)
        if not file_entry:
            raise UploadNotFoundError(f"File '{file_id}' not found in upload session '{upload_id}'.")

        expected_size = int(file_entry["size"])
        received = int(file_entry["received_bytes"])

        if offset_int > received:
            raise UploadConflictError(
                f"Chunk offset {offset_int} skips ahead of received_bytes {received} for '{file_id}'."
            )
        if content_length is not None and offset_int + int(content_length) > expected_size:
            raise UploadValidationError(
                f"Chunk exceeds declared size ({expected_size} bytes) for '{file_entry['filename']}'."
            )

        part_path = os.path.join(_session_dir(models_dir, upload_id), file_entry["part_name"])
        mode = "r+b" if os.path.exists(part_path) else "wb"
        bytes_written = 0
        max_remaining = expected_size - offset_int

        with open(part_path, mode) as f:
            f.seek(offset_int)
            while True:
                to_read = STREAM_READ_SIZE
                chunk = stream.read(to_read)
                if not chunk:
                    break
                bytes_written += len(chunk)
                if bytes_written > max_remaining:
                    raise UploadValidationError(
                        f"Chunk data exceeds declared file size ({expected_size} bytes) for '{file_entry['filename']}'."
                    )
                f.write(chunk)

        new_end = offset_int + bytes_written
        file_entry["received_bytes"] = max(received, new_end)
        session["updated_at"] = time.time()
        _write_json_atomic(_session_meta_path(models_dir, upload_id), session)

        uploaded_total, grand_total, progress = _compute_session_progress(session)
        return {
            "upload_id": upload_id,
            "file_id": file_id,
            "bytes_written": bytes_written,
            "received_bytes": file_entry["received_bytes"],
            "file_size": expected_size,
            "uploaded_bytes": uploaded_total,
            "total_bytes": grand_total,
            "progress": progress,
        }


def get_upload_session(models_dir: str, upload_id: str) -> Dict[str, Any]:
    """Return public status of a single upload session."""
    _validate_upload_id(upload_id)
    lock = _get_session_lock(upload_id)
    with lock:
        session = _read_session_unlocked(models_dir, upload_id)
        return _public_session_view(session)


def list_upload_sessions(models_dir: str) -> List[Dict[str, Any]]:
    """Return all staged/resumable upload sessions on disk."""
    root = _uploads_root(models_dir)
    if not os.path.isdir(root):
        return []
    sessions: List[Dict[str, Any]] = []
    try:
        entries = sorted(os.listdir(root))
    except OSError:
        return []

    for entry in entries:
        if not UPLOAD_ID_RE.match(entry):
            continue
        try:
            sessions.append(get_upload_session(models_dir, entry))
        except UploadError:
            continue
    return sessions


def _verify_sha256(file_path: str, expected_hex: str) -> None:
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            buf = f.read(STREAM_READ_SIZE)
            if not buf:
                break
            hasher.update(buf)
    actual = hasher.hexdigest()
    if actual != expected_hex.lower():
        raise UploadValidationError(
            f"SHA-256 checksum mismatch for '{os.path.basename(file_path)}': expected {expected_hex}, got {actual}."
        )


def complete_upload_session(
    models_dir: str,
    upload_id: str,
    unload_fn: Optional[Callable[[str], None]] = None,
    invalidate_cache_fn: Optional[Callable[[str], None]] = None,
    create_modelfile_fn: Optional[Callable[..., None]] = None,
) -> Dict[str, Any]:
    """Verify completeness, promote staged files atomically into models/<model_name>/, and generate Modelfile."""
    _validate_upload_id(upload_id)
    lock = _get_session_lock(upload_id)
    with lock:
        session = _read_session_unlocked(models_dir, upload_id)
        model_name = validate_model_name(session["model_name"], models_dir)
        overwrite = bool(session.get("overwrite", False))
        stage_dir = _session_dir(models_dir, upload_id)

        if not overwrite and model_has_completed_weights(models_dir, model_name):
            raise UploadConflictError(
                f"Model '{model_name}' already exists. Set overwrite=true to replace it."
            )

        weight_file: Optional[str] = None
        has_custom_modelfile = False
        has_local_tokenizer_files = False
        uploaded_filenames: List[str] = []

        # 1. Verify every declared file is fully present on disk (and matches sha256 if given)
        for fid, fentry in session["files"].items():
            part_path = os.path.join(stage_dir, fentry["part_name"])
            expected_size = int(fentry["size"])
            if expected_size == 0 and not os.path.exists(part_path):
                # Allow 0-byte non-weight files by creating an empty file if declared 0 bytes
                open(part_path, "wb").close()
            if not os.path.isfile(part_path):
                raise UploadValidationError(f"Missing uploaded data for '{fentry['filename']}'.")
            actual_size = os.path.getsize(part_path)
            if actual_size != expected_size:
                raise UploadValidationError(
                    f"Incomplete file '{fentry['filename']}': received {actual_size} of {expected_size} bytes."
                )
            if fentry.get("sha256"):
                _verify_sha256(part_path, fentry["sha256"])

            role = fentry["role"]
            fname = fentry["filename"]
            if role == "weight":
                weight_file = fname
            elif role == "modelfile":
                has_custom_modelfile = True
            elif role == "tokenizer" and fname in VOCAB_INDICATOR_FILES:
                has_local_tokenizer_files = True

        if not weight_file:
            raise UploadValidationError("Primary model weight file is missing.")

        # 2. Assemble final layout inside stage_dir/_final for atomic promotion
        final_stage_dir = os.path.join(stage_dir, "_final")
        if os.path.exists(final_stage_dir):
            shutil.rmtree(final_stage_dir, ignore_errors=True)
        os.makedirs(final_stage_dir, exist_ok=True)

        # Copy tokenizer from existing model if requested (and not overridden by uploaded tokenizer files)
        copy_from = (session.get("copy_tokenizer_from") or "").strip()
        if copy_from:
            src_tok = os.path.join(models_dir, copy_from, "tokenizer")
            if not os.path.isdir(src_tok):
                raise UploadValidationError(
                    f"Source model '{copy_from}' no longer has a local tokenizer/ directory."
                )
            dst_tok = os.path.join(final_stage_dir, "tokenizer")
            shutil.copytree(src_tok, dst_tok, dirs_exist_ok=True)
            if set(os.listdir(dst_tok)) & VOCAB_INDICATOR_FILES:
                has_local_tokenizer_files = True

        for fid, fentry in session["files"].items():
            part_path = os.path.join(stage_dir, fentry["part_name"])
            role = fentry["role"]
            fname = fentry["filename"]
            if role == "tokenizer":
                tok_dir = os.path.join(final_stage_dir, "tokenizer")
                os.makedirs(tok_dir, exist_ok=True)
                dest_path = os.path.join(tok_dir, fname)
                uploaded_filenames.append(f"tokenizer/{fname}")
            else:
                dest_path = os.path.join(final_stage_dir, fname)
                uploaded_filenames.append(fname)
            os.replace(part_path, dest_path)

        # 3. Promote atomically into models/<model_name>
        target_dir = os.path.join(models_dir, model_name)
        backup_dir = None
        if os.path.exists(target_dir):
            if unload_fn:
                unload_fn(model_name)
            if invalidate_cache_fn:
                invalidate_cache_fn(model_name)
            backup_dir = os.path.join(stage_dir, "_backup_old")
            os.replace(target_dir, backup_dir)

        try:
            os.replace(final_stage_dir, target_dir)
            if invalidate_cache_fn:
                invalidate_cache_fn(model_name)

            # 4. Generate Modelfile for .rkllm models unless user supplied a custom Modelfile
            model_format = "rkllm" if weight_file.lower().endswith(".rkllm") else "gguf"
            hf_path = (session.get("huggingface_path") or "").strip()
            mf_opts = dict(session.get("modelfile_options") or {})

            if model_format == "rkllm" and not has_custom_modelfile:
                system_prompt_val = mf_opts.pop("system", "") or ""
                if create_modelfile_fn is not None:
                    create_modelfile_fn(
                        huggingface_path=hf_path,
                        From=weight_file,
                        system=system_prompt_val,
                        model_name=model_name,
                        overrides=mf_opts,
                    )
                else:
                    mf_path = os.path.join(target_dir, "Modelfile")
                    with open(mf_path, "w", encoding="utf-8") as mf:
                        mf.write(f'FROM="{weight_file}"\nHUGGINGFACE_PATH="{hf_path}"\nSYSTEM="{system_prompt_val}"\n')
        except Exception:
            # Roll back target_dir if finalization step failed
            if backup_dir and os.path.exists(backup_dir):
                if os.path.exists(target_dir):
                    shutil.rmtree(target_dir, ignore_errors=True)
                os.replace(backup_dir, target_dir)
            raise

        # 5. Clean up staging dir (including backup of old overwritten model)
        shutil.rmtree(stage_dir, ignore_errors=True)
        _release_session_lock(upload_id)

        if model_format == "gguf":
            tokenizer_source = "embedded"
        elif has_local_tokenizer_files:
            tokenizer_source = "local"
        elif hf_path:
            tokenizer_source = "huggingface"
        else:
            tokenizer_source = "embedded"

        logger.info(
            "Completed upload %s -> model '%s' (format=%s, tokenizer=%s, files=%d)",
            upload_id,
            model_name,
            model_format,
            tokenizer_source,
            len(uploaded_filenames),
        )
        return {
            "status": "completed",
            "model": model_name,
            "format": model_format,
            "tokenizer_source": tokenizer_source,
            "files": sorted(uploaded_filenames),
        }


def cancel_upload_session(models_dir: str, upload_id: str) -> Dict[str, Any]:
    """Delete an upload session and all staged partial files."""
    _validate_upload_id(upload_id)
    lock = _get_session_lock(upload_id)
    with lock:
        stage_dir = _session_dir(models_dir, upload_id)
        if not os.path.isdir(stage_dir):
            raise UploadNotFoundError(f"Upload session '{upload_id}' not found.")
        shutil.rmtree(stage_dir, ignore_errors=True)
    _release_session_lock(upload_id)
    logger.info("Cancelled and removed upload session %s", upload_id)
    return {"status": "cancelled", "upload_id": upload_id}
