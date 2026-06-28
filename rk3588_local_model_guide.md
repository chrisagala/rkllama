# Running RK3588 LLM Models Locally with RKLLama

This guide documents the verified step-by-step process to download, run, and query an optimized LLM locally on an RK3588 platform using the **RKLLama** project.

---

## 1. System Verification

Before starting, verify that your Rockchip NPU driver and daemon are running. On this system (Debian GNU/Linux 12, kernel 6.1.84), the NPU is active under `/sys/devices/platform/fdab0000.npu` and managed by the `rknpu2` service.

To verify the system daemon status:
```bash
systemctl status rknpu2.service
```

Expected output:
```
● rknpu2.service - rknn server daemon
     Active: active (running)
   Main PID: 478 (rknn_server)
```

You can also check the current status and speed of the NPU devfreq device:
```bash
cat /sys/class/devfreq/fdab0000.npu/load
```
Expected output (e.g., locked to maximum performance):
```
100@1000000000Hz
```

---

## 2. Environment Setup

The virtual environment in `.venv/` contains the necessary dependencies:
- Python 3.11
- `rkllama` package (v0.0.74)
- `rknn-toolkit-lite2` (v2.3.2)
- Dynamic library: `src/rkllama/lib/librkllmrt.so` (the RKLLM runtime)

If recreating the environment from scratch, run:
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
```

---

## 3. Starting the RKLLama Server

Launch the RKLLama server in the background. It will load default configs, bind to all interfaces on port `8080`, and prepare the RKNPU context.

```bash
.venv/bin/rkllama_server --debug --models /home/radxa/rkllama/models
```

> [!NOTE]
> The `--models` directory must point to where your local models are (or will be) stored. The `--debug` flag is recommended to monitor initialization and model loading logs.

---

## 4. Downloading (Pulling) a Model

Use the client to request a model pull. The server downloads the `.rkllm` file from Hugging Face and creates the configuration metadata (`Modelfile`) automatically.

For a fast-running, lightweight test model, pull user `punchnox`'s TinyLlama-1.1B model:
```bash
.venv/bin/rkllama_client pull punchnox/Tinnyllama-1.1B-rk3588-rkllm-1.1.4/TinyLlama-1.1B-Chat-v1.0-rk3588-w8a8-opt-0-hybrid-ratio-0.5.rkllm/tinyllama-chat:1.1b
```

Once completed, verify that the model is loaded and available:
```bash
.venv/bin/rkllama_client list
```

Expected output:
```
Available models:
- tinyllama-chat:1.1b
```

---

## 5. Querying the Model

There are multiple ways to query the running model.

### Option A: REST API (curl) - Recommended for applications
Use the Ollama-compatible `/api/chat` endpoint. Since streaming is supported, you can set `"stream": false` for a single JSON response.

```bash
curl -s -X POST http://localhost:8080/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "model": "tinyllama-chat:1.1b",
    "messages": [{"role": "user", "content": "Hello, please list 3 colors. Keep it extremely short."}],
    "stream": false
  }'
```

Expected Response:
```json
{
  "created_at": "2026-06-28T07:20:26.846395Z",
  "done": true,
  "done_reason": "stop",
  "eval_count": 60,
  "eval_duration": 4948,
  "load_duration": 100000000,
  "message": {
    "content": "Sure thing! Here are the three colors you're looking for:\n\n1. Red\n2. Yellow\n3. Blue",
    "role": "assistant"
  },
  "model": "tinyllama-chat:1.1b",
  "prompt_eval_count": 34,
  "prompt_eval_duration": 198,
  "total_duration": 5166137218
}
```

### Option B: Interactive CLI Client
Start an interactive chat session:
```bash
.venv/bin/rkllama_client run tinyllama-chat:1.1b
```

To pipe input into it non-interactively:
```bash
echo "Hello, please list 3 colors. Keep it extremely short." | .venv/bin/rkllama_client run tinyllama-chat:1.1b
```

---

## 6. Known Warnings & Troubleshooting

### set affinity failed
During inference, you might see the following warnings in the server logs:
```
error: set affinity failed
```
* **Explanation**: The `rkllm` initialization attempts to bind CPU affinity to the big cores (`4, 5, 6, 7`) for optimal scheduling. If the thread context does not permit it (e.g. running under certain sandboxes or user permission restrictions), it falls back to normal scheduling.
* **Resolution**: You can ignore this warning, as inference still runs correctly on the NPU and CPU.
