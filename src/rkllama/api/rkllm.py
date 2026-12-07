import ctypes
from .classes import *
import logging
import numpy as np

logger = logging.getLogger("rkllama.rkllm")

# Define the RKLLM class, which includes initialization, inference, and release operations for the RKLLM model in the dynamic library
class RKLLM(object):
    def __init__(self, callback, model_path, model_dir, options=None, lora_model_path = None, prompt_cache_path = None, base_domain_id = 1):
        
        logger.debug(f"Initializing RKLLM model from {model_path} with options: {options}")

        # Custom Attributes
        self.format_schema = None
        self.format_type = None
        self.format_options = {}
        self.model_dir = model_dir
        self.prompt_cache_dir =f"{self.model_dir}/cache"
        
        # Multi Load model attributes
        self.base_domain_id = base_domain_id

        # Create prompt cache directory if not exists
        if not os.path.exists(self.prompt_cache_dir):
            os.makedirs(self.prompt_cache_dir)
        
        # Configure RKLLM parameters
        self.rkllm_param = RKLLMParam()
        self.rkllm_param.model_path = bytes(model_path, 'utf-8')
        self.max_context_len = int(float((options.get("num_ctx", rkllama.config.get("model", "default_num_ctx")))))
        self.rkllm_param.max_context_len = self.max_context_len
        self.rkllm_param.max_new_tokens = int(options.get("max_new_tokens", rkllama.config.get("model", "default_max_new_tokens")))
        self.rkllm_param.top_k = int(float(options.get("top_k", rkllama.config.get("model", "default_top_k"))))
        self.rkllm_param.top_p = float(options.get("top_p", rkllama.config.get("model", "default_top_p")))
        self.rkllm_param.temperature = float(options.get("temperature", rkllama.config.get("model", "default_temperature")))
        self.rkllm_param.repeat_penalty = float(options.get("repeat_penalty", rkllama.config.get("model", "default_repeat_penalty")))
        self.rkllm_param.frequency_penalty = float(options.get("frequency_penalty", rkllama.config.get("model", "default_frequency_penalty")))
        self.rkllm_param.presence_penalty = float(options.get("presence_penalty", rkllama.config.get("model", "default_presence_penalty")))
        self.rkllm_param.mirostat = int(options.get("mirostat", rkllama.config.get("model", "default_mirostat")))
        self.rkllm_param.mirostat_tau = float(options.get("mirostat_tau", rkllama.config.get("model", "default_mirostat_tau")))
        self.rkllm_param.mirostat_eta = float(options.get("mirostat_eta", rkllama.config.get("model", "default_mirostat_eta")))

        # Fixme: these parameters are not used in the current implementation, but they are set to default values
        self.rkllm_param.skip_special_token = True
        self.rkllm_param.n_keep = 0
        self.rkllm_param.is_async = False
        self.rkllm_param.ignore_eos_token = False

        # Extend parameters for RKLLM
        self.rkllm_param.extend_param.base_domain_id = self.base_domain_id
        self.rkllm_param.extend_param.embed_flash = 1
        self.rkllm_param.extend_param.n_batch = 1
        self.rkllm_param.extend_param.use_cross_attn = 0
        #self.rkllm_param.extend_param.enabled_cpus_num = multiprocessing.cpu_count()
        self.rkllm_param.extend_param.enabled_cpus_num = 4  
        #self.rkllm_param.extend_param.enabled_cpus_mask = (1<<(self.rkllm_param.extend_param.enabled_cpus_num+1))-1
        processor = rkllama.config.get("platform", "processor", None)
        if processor.lower() in ["rk3576", "rk3588"]: # Recommended new way by Rockchip
            self.rkllm_param.extend_param.enabled_cpus_mask = (1 << 4)|(1 << 5)|(1 << 6)|(1 << 7)
        else:
            self.rkllm_param.extend_param.enabled_cpus_mask = (1 << 0)|(1 << 1)|(1 << 2)|(1 << 3)
        
        
        # Initialization of the RKLLM model
        self.handle = RKLLM_Handle_t()
        self.rkllm_init = rkllm_lib.rkllm_init
        self.rkllm_init.argtypes = [ctypes.POINTER(RKLLM_Handle_t), ctypes.POINTER(RKLLMParam), ctypes.POINTER(RKLLMCallback)]
        self.rkllm_init.restype = ctypes.c_int
        self.callback = RKLLMCallback()
        self.callback.result_callback = callback
        self.callback.result_userdata = None
        self.callback.tokenizer_callback = LLMTokenizerCallback_type()
        self.callback.tokenizer_userdata = None
        self.callback.embed_callback = LLMGetEmbedCallback_type()
        self.callback.embed_userdata = None
        ret = self.rkllm_init(ctypes.byref(self.handle), ctypes.byref(self.rkllm_param), ctypes.byref(self.callback))
        if(ret != 0):
            raise RuntimeError(f"Failed to initialize RKLLM model: {ret}")

        
        self.rkllm_run = rkllm_lib.rkllm_run
        self.rkllm_run.argtypes = [RKLLM_Handle_t, ctypes.POINTER(RKLLMInput), ctypes.POINTER(RKLLMInferParam), ctypes.c_void_p]
        self.rkllm_run.restype = ctypes.c_int

        self.set_chat_template = rkllm_lib.rkllm_set_chat_template
        self.set_chat_template.argtypes = [RKLLM_Handle_t, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
        self.set_chat_template.restype = ctypes.c_int
        
        self.set_function_tools_ = rkllm_lib.rkllm_set_function_tools
        self.set_function_tools_.argtypes = [RKLLM_Handle_t, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
        self.set_function_tools_.restype = ctypes.c_int

        self.rkllm_destroy = rkllm_lib.rkllm_destroy
        self.rkllm_destroy.argtypes = [RKLLM_Handle_t]
        self.rkllm_destroy.restype = ctypes.c_int

        self.rkllm_clear_kv_cache = rkllm_lib.rkllm_clear_kv_cache
        self.rkllm_clear_kv_cache.argtypes = [RKLLM_Handle_t, ctypes.c_int , ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int) ]
        self.rkllm_clear_kv_cache.restype = ctypes.c_int

        self.rkllm_get_kv_cache_size = getattr(rkllm_lib, "rkllm_get_kv_cache_size", None)
        if self.rkllm_get_kv_cache_size is not None:
            self.rkllm_get_kv_cache_size.argtypes = [RKLLM_Handle_t, ctypes.POINTER(ctypes.c_int)]
            self.rkllm_get_kv_cache_size.restype = ctypes.c_int

        self.rkllm_abort = rkllm_lib.rkllm_abort

        # CHeck if chat template options are provided
        if all(item in options for item in ["system_prompt","prompt_prefix","prompt_postfix"]): 
            system_prompt = options.get("system_prompt")
            prompt_prefix = options.get("prompt_prefix")
            prompt_postfix = options.get("prompt_postfix")
            self.set_chat_template(self.handle, ctypes.c_char_p(system_prompt.encode('utf-8')), ctypes.c_char_p(prompt_prefix.encode('utf-8')), ctypes.c_char_p(prompt_postfix.encode('utf-8')))

        self.lora_adapter_path = None
        self.lora_model_name = None
        self.rkllm_lora_params = None
        if lora_model_path:
            self.lora_adapter_path = lora_model_path
            self.lora_adapter_name = "test"

            lora_adapter = RKLLMLoraAdapter()
            ctypes.memset(ctypes.byref(lora_adapter), 0, ctypes.sizeof(RKLLMLoraAdapter))
            lora_adapter.lora_adapter_path = ctypes.c_char_p((self.lora_adapter_path).encode('utf-8'))
            lora_adapter.lora_adapter_name = ctypes.c_char_p((self.lora_adapter_name).encode('utf-8'))
            lora_adapter.scale = 1.0

            rkllm_load_lora = rkllm_lib.rkllm_load_lora
            rkllm_load_lora.argtypes = [RKLLM_Handle_t, ctypes.POINTER(RKLLMLoraAdapter)]
            rkllm_load_lora.restype = ctypes.c_int
            rkllm_load_lora(self.handle, ctypes.byref(lora_adapter))
            rkllm_lora_params = RKLLMLoraParam()
            rkllm_lora_params.lora_adapter_name = ctypes.c_char_p((self.lora_adapter_name).encode('utf-8'))
        

        self.rkllm_infer_params = RKLLMInferParam()
        ctypes.memset(ctypes.byref(self.rkllm_infer_params), 0, ctypes.sizeof(RKLLMInferParam))
        self.rkllm_infer_params.lora_params = ctypes.pointer(self.rkllm_lora_params) if self.rkllm_lora_params else None
        self.rkllm_infer_params.keep_history = 0
        self.rkllm_infer_params.max_new_tokens = int(options.get("max_new_tokens", rkllama.config.get("model", "default_max_new_tokens")))
        


        self.rkllm_load_prompt_cache = rkllm_lib.rkllm_load_prompt_cache
        self.rkllm_load_prompt_cache.argtypes = [RKLLM_Handle_t, ctypes.c_char_p]
        self.rkllm_load_prompt_cache.restype = ctypes.c_int
        
        self.tools = None

    def get_sampling_parameters(self, options):
        
        # Set default sampling parameterf for request
        rkllm_sampling_param = RKLLMSamplingParam()
        rkllm_sampling_param.top_k = int(rkllama.config.get("model", "default_top_k"))
        rkllm_sampling_param.top_p = float(rkllama.config.get("model", "default_top_p"))
        rkllm_sampling_param.temperature =  float(rkllama.config.get("model", "default_temperature"))
        rkllm_sampling_param.repeat_penalty = float(rkllama.config.get("model", "default_repeat_penalty"))
        rkllm_sampling_param.frequency_penalty = float(rkllama.config.get("model", "default_frequency_penalty"))
        rkllm_sampling_param.presence_penalty = float( rkllama.config.get("model", "default_presence_penalty"))
        rkllm_sampling_param.mirostat = int(rkllama.config.get("model", "default_mirostat"))
        rkllm_sampling_param.mirostat_tau = float(rkllama.config.get("model", "default_mirostat_tau"))
        rkllm_sampling_param.mirostat_eta = float(rkllama.config.get("model", "default_mirostat_eta"))  

        # Set the max token new parameters for inference
        max_new_tokens = int(rkllama.config.get("model", "default_max_new_tokens"))

        # Add the sampling parameters if exists in the options
        if options:
            
            rkllm_sampling_param.top_k = int(options.get("top_k")) if "top_k" in options else rkllm_sampling_param.top_k 
            rkllm_sampling_param.top_p = float(options.get("top_p")) if "top_p" in options else rkllm_sampling_param.top_p 
            rkllm_sampling_param.temperature =  float(options.get("temperature")) if "temperature" in options else rkllm_sampling_param.temperature 
            rkllm_sampling_param.repeat_penalty = float(options.get("repeat_penalty")) if "repeat_penalty" in options else rkllm_sampling_param.repeat_penalty
            rkllm_sampling_param.frequency_penalty = float(options.get("frequency_penalty")) if "frequency_penalty" in options else rkllm_sampling_param.frequency_penalty
            rkllm_sampling_param.presence_penalty = float(options.get("presence_penalty")) if "presence_penalty" in options else rkllm_sampling_param.presence_penalty
            rkllm_sampling_param.mirostat = int(options.get("mirostat")) if "mirostat" in options else rkllm_sampling_param.mirostat
            rkllm_sampling_param.mirostat_tau = float(options.get("mirostat_tau")) if "mirostat_tau" in options else rkllm_sampling_param.mirostat_tau
            rkllm_sampling_param.mirostat_eta = float(options.get("mirostat_eta")) if "mirostat_eta" in options else rkllm_sampling_param.mirostat_eta  
            max_new_tokens = int(options.get("max_new_tokens")) if "max_new_tokens" in options else max_new_tokens

        # Return sampling parameters for the request    
        return rkllm_sampling_param, max_new_tokens

    def tokens_to_ctypes_array(self, tokens, ctype):
        return (ctype * len(tokens))(*tokens)
    
    def increase_prompt_cache_num_messages(self, file_id: str, delta: int = 1) -> str:
        """
        Add a value to the 3-digit message counter of a chat session ID.
        Example: Ab3Kf91LpQx2_002 + 1 -> Ab3Kf91LpQx2_003
        """

        base = file_id[:-4]          # remove "_NNN"
        count = int(file_id[-3:])    # extract NNN
        new_count = count + delta

        # Return the new name to save
        return f"{base}_{new_count:03d}"

    def set_function_tools(self, system_prompt, tools, tool_response_str):
        if self.tools is None or not self.tools == tools:
            self.tools = tools
            self.set_function_tools_(self.handle, ctypes.c_char_p(system_prompt.encode('utf-8')), ctypes.c_char_p(tools.encode('utf-8')),  ctypes.c_char_p(tool_response_str.encode('utf-8')))

    def run(self, *param):
        
        # Get the arguments
        inference_mode, model_input_type, input , options = param

        # Declare Empty Prompt Cache
        prompt_cache_file = None

        # Define the input object
        rkllm_input = RKLLMInput()
        rkllm_input.input_type = model_input_type
        
        # Set the inference mode
        self.rkllm_infer_params.mode = inference_mode
        
        # Set sampling parameters of the request
        sampling_params, max_new_tokens = self.get_sampling_parameters(options)
        if sampling_params is not None:
            self.rkllm_infer_params.sampling_params = ctypes.pointer(sampling_params)
        if max_new_tokens is not None:
            self.rkllm_infer_params.max_new_tokens = max_new_tokens
        logger.debug(f"Max new tokens for the current inference: {max_new_tokens}. Current sampling parameters: {options}")



        # Check the model type to construct parameters
        if model_input_type == RKLLMInputType.RKLLM_INPUT_TOKEN:
            token_input, prompt_cache_file = input
            if max_new_tokens is not None and self.max_context_len > 0 and len(token_input) < self.max_context_len:
                clamped_new = max(1, min(max_new_tokens, self.max_context_len - len(token_input)))
                if clamped_new != max_new_tokens:
                    logger.debug(f"Clamping max_new_tokens from {max_new_tokens} to {clamped_new} (prompt={len(token_input)}, max_ctx={self.max_context_len})")
                    self.rkllm_infer_params.max_new_tokens = clamped_new
            token_array = (ctypes.c_int * len(token_input))(*token_input)
            
            rkllm_input.input_data.token_input.input_ids = ctypes.cast(token_array, ctypes.POINTER(ctypes.c_int32))
            rkllm_input.input_data.token_input.n_tokens = ctypes.c_size_t(len(token_input))
            
        elif model_input_type == RKLLMInputType.RKLLM_INPUT_PROMPT:
            input_text, prompt_cache_file = input

            # Set role="user" so librkllmrt applies the model's embedded chat template
            rkllm_input.role = b"user"
            if options and "enable_thinking" in options:
                think_val = options.get("enable_thinking")
                rkllm_input.enable_thinking = (
                    think_val
                    if isinstance(think_val, bool)
                    else str(think_val).strip().lower() in ("true", "1", "yes", "on")
                )
            else:
                rkllm_input.enable_thinking = False

            # Prompt
            prompt_bytes = input_text.encode("utf-8")
            rkllm_input.input_data.prompt_input = prompt_bytes
        
        elif model_input_type == RKLLMInputType.RKLLM_INPUT_EMBED:
            embed_input, prompt_cache_file = input
            num_tokens, embd_size = embed_input.shape

            flat = embed_input.ravel().astype(np.float32)
            embed_array = (ctypes.c_float * flat.size)(*flat)
 
            rkllm_input.input_data.embed_input.embed = ctypes.cast(embed_array, ctypes.POINTER(ctypes.c_float))
            rkllm_input.input_data.embed_input.n_tokens = ctypes.c_size_t(num_tokens)
        
        elif model_input_type == RKLLMInputType.RKLLM_INPUT_MULTIMODAL:
            if len(input) == 15:
                (
                    prompt_input,
                    image_embed,
                    n_image_tokens,
                    image_width,
                    image_height,
                    num_images,
                    video_embed,
                    n_frame_per_video,
                    frame_width,
                    frame_height,
                    n_video,
                    audio_embed,
                    n_audio_tokens,
                    num_audio,
                    prompt_cache_file,
                ) = input
            else:
                (
                    prompt_input,
                    image_embed,
                    n_image_tokens,
                    image_width,
                    image_height,
                    num_images,
                    video_embed,
                    n_frame_per_video,
                    frame_width,
                    frame_height,
                    n_video,
                    prompt_cache_file,
                ) = input
                audio_embed, n_audio_tokens, num_audio = None, 0, 0

            # Keep C-pointer backing buffers alive for the duration of rkllm_run
            _mm_keepalive = []
            opts = options or {}

            rkllm_input.role = b"user"
            if "enable_thinking" in opts:
                think_val = opts.get("enable_thinking")
                rkllm_input.enable_thinking = (
                    think_val
                    if isinstance(think_val, bool)
                    else str(think_val).strip().lower() in ("true", "1", "yes", "on")
                )
            else:
                rkllm_input.enable_thinking = False

            prompt_bytes = prompt_input.encode("utf-8")
            _mm_keepalive.append(prompt_bytes)
            rkllm_input.input_data.multimodal_input.prompt = prompt_bytes

            # Populate image, video, and audio modalities independently (supports simultaneous image + audio)
            if num_images and num_images > 0 and image_embed is not None:
                logger.debug(
                    f"Running multimodal inference with {num_images} image(s), "
                    f"{image_width}x{image_height}, {n_image_tokens} image tokens."
                )
                img_arr = np.ascontiguousarray(image_embed, dtype=np.float32).ravel()
                img_start_b = str(opts.get("img_start", "")).encode("utf-8")
                img_end_b = str(opts.get("img_end", "")).encode("utf-8")
                img_content_b = str(opts.get("img_content", "")).encode("utf-8")
                _mm_keepalive.extend([img_arr, img_start_b, img_end_b, img_content_b])

                rkllm_input.input_data.multimodal_input.image.image_embed = img_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                rkllm_input.input_data.multimodal_input.image.n_image_tokens = ctypes.c_size_t(int(n_image_tokens))
                rkllm_input.input_data.multimodal_input.image.n_image = ctypes.c_size_t(int(num_images))
                rkllm_input.input_data.multimodal_input.image.image_start = img_start_b
                rkllm_input.input_data.multimodal_input.image.image_end = img_end_b
                rkllm_input.input_data.multimodal_input.image.image_content = img_content_b
                rkllm_input.input_data.multimodal_input.image.image_width = ctypes.c_size_t(int(image_width or 0))
                rkllm_input.input_data.multimodal_input.image.image_height = ctypes.c_size_t(int(image_height or 0))

            if n_video and n_video > 0 and video_embed is not None:
                logger.debug(
                    f"Running multimodal inference with {n_video} video(s), "
                    f"{frame_width}x{frame_height}, {n_frame_per_video} frames/video."
                )
                vid_arr = np.ascontiguousarray(video_embed, dtype=np.float32).ravel()
                vid_start_b = str(opts.get("video_start", "")).encode("utf-8")
                vid_end_b = str(opts.get("video_end", "")).encode("utf-8")
                vid_content_b = str(opts.get("video_content", "")).encode("utf-8")
                _mm_keepalive.extend([vid_arr, vid_start_b, vid_end_b, vid_content_b])

                rkllm_input.input_data.multimodal_input.video.video_embed = vid_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                rkllm_input.input_data.multimodal_input.video.n_frame_per_video = ctypes.c_size_t(int(n_frame_per_video or 0))
                rkllm_input.input_data.multimodal_input.video.n_video = ctypes.c_size_t(int(n_video))
                rkllm_input.input_data.multimodal_input.video.video_start = vid_start_b
                rkllm_input.input_data.multimodal_input.video.video_end = vid_end_b
                rkllm_input.input_data.multimodal_input.video.video_content = vid_content_b
                rkllm_input.input_data.multimodal_input.video.frame_width = ctypes.c_size_t(int(frame_width or 0))
                rkllm_input.input_data.multimodal_input.video.frame_height = ctypes.c_size_t(int(frame_height or 0))

            if num_audio and num_audio > 0 and audio_embed is not None:
                logger.debug(
                    f"Running multimodal inference with {num_audio} audio clip(s), "
                    f"{n_audio_tokens} audio tokens."
                )
                aud_arr = np.ascontiguousarray(audio_embed, dtype=np.float32).ravel()
                aud_start_b = str(opts.get("audio_start", "<|audio>")).encode("utf-8")
                aud_end_b = str(opts.get("audio_end", "<audio|>")).encode("utf-8")
                aud_content_b = str(opts.get("audio_content", "<|audio|>")).encode("utf-8")
                _mm_keepalive.extend([aud_arr, aud_start_b, aud_end_b, aud_content_b])

                rkllm_input.input_data.multimodal_input.audio.audio_embed = aud_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                rkllm_input.input_data.multimodal_input.audio.n_audio_tokens = ctypes.c_size_t(int(n_audio_tokens))
                rkllm_input.input_data.multimodal_input.audio.n_audio = ctypes.c_size_t(int(num_audio))
                rkllm_input.input_data.multimodal_input.audio.audio_start = aud_start_b
                rkllm_input.input_data.multimodal_input.audio.audio_end = aud_end_b
                rkllm_input.input_data.multimodal_input.audio.audio_content = aud_content_b

            # Reset chat template. Input already generated by the tokenizer
            self.set_chat_template(self.handle, ctypes.c_char_p(b""), ctypes.c_char_p(b""), ctypes.c_char_p(b""))

        # Prepare prompt caching (supports either (load_file, save_file) tuple or legacy string)
        load_cache_file = None
        save_cache_file = None
        if isinstance(prompt_cache_file, tuple) and len(prompt_cache_file) == 2:
            load_cache_file, save_cache_file = prompt_cache_file
        elif isinstance(prompt_cache_file, str) and prompt_cache_file:
            load_cache_file = prompt_cache_file
            save_cache_file = self.increase_prompt_cache_num_messages(prompt_cache_file, 2)

        self.rkllm_infer_params.prompt_cache_params = None
        self.prompt_cache_params = None
        load_cache_path = os.path.join(self.prompt_cache_dir, load_cache_file) if load_cache_file else None
        save_cache_path = os.path.join(self.prompt_cache_dir, save_cache_file) if save_cache_file else None

        if load_cache_path:
            if os.path.isfile(load_cache_path):
                logger.debug(f"Loading prompt cache file: {load_cache_file}")
                self.rkllm_load_prompt_cache(self.handle, ctypes.c_char_p(load_cache_path.encode('utf-8')))
            else:
                logger.debug(f"Prompt cache file not found (starting fresh prefill): {load_cache_file}")

        if save_cache_path:
            logger.debug(f"New prompt cache file will be created after inference: {save_cache_file}")
            self.prompt_cache_params = RKLLMPromptCacheParam()
            self.prompt_cache_params.save_prompt_cache = 1
            self.prompt_cache_params.prompt_cache_path = ctypes.c_char_p(save_cache_path.encode('utf-8'))
            self.rkllm_infer_params.prompt_cache_params = ctypes.pointer(self.prompt_cache_params)

        # Run the RKLLM model with the input
        ret = 0
        try:
            logger.debug("Executing rkllm inference...")
            ret = self.rkllm_run(self.handle, ctypes.byref(rkllm_input), ctypes.byref(self.rkllm_infer_params), None)
            logger.debug(f"Finished inference (ret={ret})")
        finally:
            # Always reset per-request pointers so subsequent calls cannot dangle or reuse stale cache params
            self.rkllm_infer_params.sampling_params = None
            self.rkllm_infer_params.prompt_cache_params = None
            self.prompt_cache_params = None
            self.rkllm_infer_params.max_new_tokens = 0

        if ret != 0:
            logger.error(f"rkllm_run returned error code {ret}")
            if save_cache_path and os.path.isfile(save_cache_path):
                try:
                    os.remove(save_cache_path)
                except OSError:
                    pass
        elif load_cache_path and load_cache_path != save_cache_path and os.path.isfile(load_cache_path):
            logger.debug(f"Removing old prompt cache file: {load_cache_file}")
            try:
                os.remove(load_cache_path)
            except OSError:
                pass

        return ret

    def abort(self):
        return self.rkllm_abort(self.handle)
    
    def clear_cache(self):
        return self.rkllm_clear_kv_cache(self.handle, 1, None, None)

    def release(self):
        self.rkllm_destroy(self.handle)
