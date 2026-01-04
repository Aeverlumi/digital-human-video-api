"""
数字人长视频生产 - 简化版 FastAPI
专注于 Index-TTS2 语音生成 + 数字人视频驱动
"""

import os
import json
import time
import uuid
import requests
import websocket
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional, List
import logging
import subprocess

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('new-fastapi.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ==================== 配置 ====================
# ComfyUI 服务器地址
COMFYUI_SERVER = "192.168.50.171:8188"
COMFYUI_API_URL = f"http://{COMFYUI_SERVER}"

# 本地资源路径
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCAL_DIR = os.path.dirname(os.path.abspath(__file__))  # new-fastapi 目录
REF_AUDIO_DIR = os.path.join(BASE_DIR, "参考音色音频")
INIT_IMAGE_DIR = os.path.join(BASE_DIR, "人物首帧图片")
OUTPUT_DIR = os.path.join(LOCAL_DIR, "output")  # 保存在 new-fastapi/output
OUTPUT_AUDIO_DIR = os.path.join(OUTPUT_DIR, "audio")
OUTPUT_VIDEO_DIR = os.path.join(OUTPUT_DIR, "video")

# 工作流模板路径
TTS_WORKFLOW_PATH = os.path.join(BASE_DIR, "Index TTS2-single or two person.json")
DIGITAL_HUMAN_WORKFLOW_PATH = os.path.join(BASE_DIR, "【AI20241122006】图片数字人.json")

# 确保输出目录存在
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_AUDIO_DIR, exist_ok=True)
os.makedirs(OUTPUT_VIDEO_DIR, exist_ok=True)

# ==================== 人物配置 ====================
# 音色配置：人物名称 -> 参考音频文件名
VOICE_CONFIG = {
    "中国女1": "中国女1.wav",
    "中国女2": "中国女2.wav",
    "中国男1": "中国男1.wav",
    "美国男1": "美国男1.wav",
}

# 形象配置：人物名称 -> 可用的首帧图片列表
IMAGE_CONFIG = {
    "中国女1": [
        "中国女1_侧坐(牛仔外套).png",
        "中国女1_全身前侧(白衣粉裙).png",
        "中国女1_前侧(白色针织衫).png",
        "中国女1_正坐(牛仔外套).png",
    ],
    "中国女2": [
        "中国女2_侧坐.png",
        "中国女2_正坐.png",
    ],
    "中国男1": [
        "中国男1_正坐.jpg",
    ],
    "美国男1": [
        "美国男1_正坐.png",
    ],
}

# =========================================================

app = FastAPI(
    title="数字人长视频生产 API",
    description="使用 Index-TTS2 生成语音，驱动数字人视频",
    version="1.0.0"
)


# ==================== 请求模型 ====================
class TTSRequest(BaseModel):
    """TTS 语音生成请求"""
    text: str  # 要合成的文本
    character: str  # 人物名称，如 "中国女1"
    output_filename: Optional[str] = None  # 输出文件名，不指定则自动生成


class DigitalHumanRequest(BaseModel):
    """数字人视频生成请求"""
    audio_path: str  # 音频文件路径（ComfyUI input 目录下的路径）
    image_path: str  # 图片文件路径（ComfyUI input 目录下的路径）
    output_filename: Optional[str] = None  # 输出文件名


class FullPipelineRequest(BaseModel):
    """完整流程请求：文本 -> 语音 -> 数字人视频"""
    text: str  # 要合成的文本
    character: str  # 人物名称
    image_style: Optional[str] = None  # 图片风格，如 "正坐"，不指定则使用第一个


# ==================== ComfyUI 工具函数 ====================
def upload_file_to_comfyui(file_path: str, subfolder: str = "") -> str:
    """
    上传文件到 ComfyUI 的 input 目录
    
    Args:
        file_path: 本地文件路径
        subfolder: ComfyUI input 下的子目录
    
    Returns:
        上传后的文件名
    """
    filename = os.path.basename(file_path)
    
    with open(file_path, 'rb') as f:
        files = {
            'image': (filename, f, 'application/octet-stream'),
        }
        data = {
            'type': 'input',
            'subfolder': subfolder,
            'overwrite': 'true'
        }
        
        response = requests.post(
            f"{COMFYUI_API_URL}/upload/image",
            files=files,
            data=data
        )
        
        if response.status_code == 200:
            result = response.json()
            logger.info(f"文件上传成功: {filename} -> {result}")
            return result.get('name', filename)
        else:
            logger.error(f"文件上传失败: {response.text}")
            raise Exception(f"文件上传失败: {response.text}")


def queue_prompt(prompt: dict) -> str:
    """
    向 ComfyUI 提交工作流
    
    Args:
        prompt: ComfyUI prompt 字典
    
    Returns:
        prompt_id
    """
    client_id = str(uuid.uuid4())
    
    payload = {
        "prompt": prompt,
        "client_id": client_id
    }
    
    response = requests.post(
        f"{COMFYUI_API_URL}/prompt",
        json=payload
    )
    
    if response.status_code == 200:
        result = response.json()
        prompt_id = result.get('prompt_id')
        logger.info(f"工作流已提交: prompt_id={prompt_id}")
        return prompt_id
    else:
        logger.error(f"工作流提交失败: {response.text}")
        raise Exception(f"工作流提交失败: {response.text}")


def wait_for_completion(prompt_id: str, timeout: int = 600, poll_interval: int = 3) -> dict:
    """
    等待工作流完成（轮询方式）
    
    Args:
        prompt_id: 工作流 ID
        timeout: 超时时间（秒）
        poll_interval: 轮询间隔（秒）
    
    Returns:
        输出结果
    """
    start_time = time.time()
    
    while time.time() - start_time < timeout:
        try:
            # 查询历史记录
            history_response = requests.get(f"{COMFYUI_API_URL}/history/{prompt_id}")
            if history_response.status_code == 200:
                history = history_response.json()
                if prompt_id in history:
                    # 任务已完成
                    outputs = history.get(prompt_id, {}).get('outputs', {})
                    if outputs:
                        logger.info(f"工作流执行完成: {prompt_id}")
                        return outputs
            
            # 等待后继续轮询
            logger.info(f"等待任务完成: {prompt_id} ({int(time.time() - start_time)}s)")
            time.sleep(poll_interval)
            
        except Exception as e:
            logger.error(f"查询任务状态失败: {e}")
            time.sleep(poll_interval)
    
    raise Exception(f"等待任务超时: {prompt_id}")


def get_output_files(outputs: dict, node_id: str) -> list:
    """从输出结果中提取文件列表"""
    node_output = outputs.get(node_id, {})
    
    # 尝试获取音频文件
    if 'audio' in node_output:
        return node_output['audio']
    
    # 尝试获取视频文件 (VHS_VideoCombine 输出)
    if 'gifs' in node_output:
        return node_output['gifs']
    
    if 'videos' in node_output:
        return node_output['videos']
    
    # 尝试获取图片文件
    if 'images' in node_output:
        return node_output['images']
    
    return []


def find_video_output(outputs: dict) -> tuple:
    """
    在输出中查找视频文件
    
    Returns:
        (node_id, file_list) 或 (None, [])
    """
    # 优先检查常见的视频输出节点
    for node_id in ["58", "40", "146"]:
        files = get_output_files(outputs, node_id)
        if files:
            return node_id, files
    
    # 遍历所有节点
    for node_id, node_output in outputs.items():
        if 'gifs' in node_output:
            return node_id, node_output['gifs']
        if 'videos' in node_output:
            return node_id, node_output['videos']
    
    return None, []


def download_file_from_comfyui(filename: str, subfolder: str, file_type: str, local_path: str) -> str:
    """
    从 ComfyUI 服务器下载文件到本地
    
    Args:
        filename: 文件名
        subfolder: 子目录
        file_type: 文件类型 (output/input/temp)
        local_path: 本地保存路径
    
    Returns:
        本地文件路径
    """
    url = f"{COMFYUI_API_URL}/view"
    params = {
        "filename": filename,
        "subfolder": subfolder,
        "type": file_type
    }
    
    response = requests.get(url, params=params, stream=True)
    
    if response.status_code == 200:
        with open(local_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        logger.info(f"文件下载成功: {filename} -> {local_path}")
        return local_path
    else:
        logger.error(f"文件下载失败: {response.text}")
        raise Exception(f"文件下载失败: {response.text}")


# ==================== 数字人视频生成 ====================
def format_duration(seconds: float) -> str:
    """
    将秒数转换为 "分:秒" 格式
    例如：65.5 -> "1:05", 12.3 -> "0:12"
    """
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes}:{secs:02d}"


def build_digital_human_prompt(
    image_filename: str,
    audio_filename: str,
    output_prefix: str,
    video_duration: str = "0:25",
    width: int = 480,
    height: int = 832
) -> dict:
    """
    构建数字人视频的 ComfyUI prompt
    基于 api/【AI20241122006】api图片数字人.json 的格式
    
    Args:
        image_filename: 人物图片文件名（已上传到 ComfyUI input 目录）
        audio_filename: 音频文件名（已上传到 ComfyUI input 目录）
        output_prefix: 输出文件前缀
        video_duration: 视频时长，格式 "分:秒"（如 "0:12"）或秒数（如 "12"）
        width: 视频宽度
        height: 视频高度
    
    Returns:
        ComfyUI prompt 字典
    """
    # 如果传入的是纯秒数，转换为 "分:秒" 格式
    if ":" not in str(video_duration):
        video_duration = format_duration(float(video_duration))
    prompt = {
        "33": {
            "inputs": {"image": image_filename},
            "class_type": "LoadImage",
            "_meta": {"title": "加载图像"}
        },
        "34": {
            "inputs": {"value": width},
            "class_type": "PrimitiveInt",
            "_meta": {"title": "Int"}
        },
        "35": {
            "inputs": {"value": height},
            "class_type": "PrimitiveInt",
            "_meta": {"title": "Int"}
        },
        "36": {
            "inputs": {"text": "在说话"},
            "class_type": "CR Text",
            "_meta": {"title": "🔤 CR Text"}
        },
        "37": {
            "inputs": {"audio": audio_filename},
            "class_type": "LoadAudio",
            "_meta": {"title": "加载音频"}
        },
        "38": {
            "inputs": {
                "start_time": "0:00",
                "end_time": video_duration,
                "audio": ["37", 0]
            },
            "class_type": "AudioCrop",
            "_meta": {"title": "AudioCrop"}
        },
        "39": {
            "inputs": {
                "lora": "wan/Wan21_T2V_14B_lightx2v_cfg_step_distill_lora_rank32.safetensors",
                "strength": 0.8,
                "low_mem_load": False,
                "merge_loras": False
            },
            "class_type": "WanVideoLoraSelect",
            "_meta": {"title": "WanVideo Lora Select"}
        },
        "41": {
            "inputs": {
                "blocks_to_swap": 20,
                "offload_img_emb": False,
                "offload_txt_emb": False,
                "use_non_blocking": True,
                "vace_blocks_to_swap": 0,
                "prefetch_blocks": 0,
                "block_swap_debug": False
            },
            "class_type": "WanVideoBlockSwap",
            "_meta": {"title": "WanVideo Block Swap"}
        },
        "42": {
            "inputs": {
                "model": "TencentGameMate/chinese-wav2vec2-base",
                "base_precision": "fp16",
                "load_device": "main_device"
            },
            "class_type": "DownloadAndLoadWav2VecModel",
            "_meta": {"title": "(Down)load Wav2Vec Model"}
        },
        "43": {
            "inputs": {
                "model": "Wan2_1-I2V-14B-720P_fp8_e4m3fn.safetensors",
                "base_precision": "fp16",
                "quantization": "disabled",
                "load_device": "offload_device",
                "attention_mode": "sageattn",
                "block_swap_args": ["41", 0],
                "lora": ["39", 0],
                "multitalk_model": ["61", 0]
            },
            "class_type": "WanVideoModelLoader",
            "_meta": {"title": "WanVideo Model Loader"}
        },
        "44": {
            "inputs": {
                "model_name": "wan/umt5_xxl_fp16.safetensors",
                "precision": "bf16",
                "load_device": "offload_device",
                "quantization": "disabled"
            },
            "class_type": "LoadWanVideoT5TextEncoder",
            "_meta": {"title": "WanVideo T5 Text Encoder Loader"}
        },
        "45": {
            "inputs": {
                "chunk_fade_shape": "linear",
                "chunk_length": 10,
                "chunk_overlap": 0.1,
                "audio": ["38", 0]
            },
            "class_type": "AudioSeparation",
            "_meta": {"title": "AudioSeparation"}
        },
        "46": {
            "inputs": {
                "strength_1": 1,
                "strength_2": 1,
                "crop": "center",
                "combine_embeds": "average",
                "force_offload": True,
                "tiles": 0,
                "ratio": 0.5,
                "clip_vision": ["56", 0],
                "image_1": ["47", 0]
            },
            "class_type": "WanVideoClipVisionEncode",
            "_meta": {"title": "WanVideo ClipVision Encode"}
        },
        "47": {
            "inputs": {
                "width": ["34", 0],
                "height": ["35", 0],
                "upscale_method": "lanczos",
                "keep_proportion": "crop",
                "pad_color": "0, 0, 0",
                "crop_position": "center",
                "divisible_by": 16,
                "device": "cpu",
                "image": ["33", 0]
            },
            "class_type": "ImageResizeKJv2",
            "_meta": {"title": "Resize Image v2"}
        },
        "48": {
            "inputs": {"audio": ["38", 0]},
            "class_type": "Audio Duration (mtb)",
            "_meta": {"title": "Audio Duration (mtb)"}
        },
        "49": {
            "inputs": {"value": "a*25", "a": ["53", 1]},
            "class_type": "SimpleMath+",
            "_meta": {"title": "🔧 Simple Math"}
        },
        "50": {
            "inputs": {
                "steps": 4,
                "cfg": 1.0,
                "shift": 11.0,
                "seed": 929148165405398,
                "force_offload": True,
                "scheduler": "dpm++_sde",
                "riflex_freq_index": 0,
                "denoise_strength": 1,
                "batched_cfg": False,
                "rope_function": "comfy",
                "start_step": 0,
                "end_step": -1,
                "add_noise_to_samples": False,
                "model": ["43", 0],
                "image_embeds": ["51", 0],
                "text_embeds": ["57", 0],
                "multitalk_embeds": ["52", 0]
            },
            "class_type": "WanVideoSampler",
            "_meta": {"title": "WanVideo Sampler"}
        },
        "51": {
            "inputs": {
                "width": ["47", 1],
                "height": ["47", 2],
                "frame_window_size": 81,
                "motion_frame": 25,
                "force_offload": False,
                "colormatch": "mkl",
                "tiled_vae": False,
                "mode": "infinitetalk",
                "vae": ["60", 0],
                "start_image": ["47", 0],
                "clip_embeds": ["46", 0]
            },
            "class_type": "WanVideoImageToVideoMultiTalk",
            "_meta": {"title": "WanVideo Long I2V Multi/InfiniteTalk"}
        },
        "52": {
            "inputs": {
                "normalize_loudness": True,
                "num_frames": ["49", 0],
                "fps": 25,
                "audio_scale": 1,
                "audio_cfg_scale": 1,
                "multi_audio_type": "para",
                "wav2vec_model": ["42", 0],
                "audio_1": ["45", 3]
            },
            "class_type": "MultiTalkWav2VecEmbeds",
            "_meta": {"title": "Multi/InfiniteTalk Wav2vec2 Embeds"}
        },
        "53": {
            "inputs": {"value": "a/1000", "a": ["48", 0]},
            "class_type": "SimpleMath+",
            "_meta": {"title": "🔧 Simple Math"}
        },
        "54": {
            "inputs": {"start": 0, "length": -1, "image": ["55", 0]},
            "class_type": "ImageFromBatch+",
            "_meta": {"title": "🔧 Image From Batch"}
        },
        "55": {
            "inputs": {
                "enable_vae_tiling": False,
                "tile_x": 272,
                "tile_y": 272,
                "tile_stride_x": 144,
                "tile_stride_y": 128,
                "normalization": "default",
                "vae": ["60", 0],
                "samples": ["50", 0]
            },
            "class_type": "WanVideoDecode",
            "_meta": {"title": "WanVideo Decode"}
        },
        "56": {
            "inputs": {"clip_name": "wan/clip_vision_h.safetensors"},
            "class_type": "CLIPVisionLoader",
            "_meta": {"title": "加载CLIP视觉"}
        },
        "57": {
            "inputs": {
                "positive_prompt": "The person in the image is speaking.",
                "negative_prompt": "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走",
                "force_offload": True,
                "use_disk_cache": False,
                "device": "gpu",
                "t5": ["44", 0]
            },
            "class_type": "WanVideoTextEncode",
            "_meta": {"title": "WanVideo TextEncode"}
        },
        "58": {
            "inputs": {
                "frame_rate": 25,
                "loop_count": 0,
                "filename_prefix": output_prefix,
                "format": "video/h264-mp4",
                "pix_fmt": "yuv420p",
                "crf": 19,
                "save_metadata": True,
                "trim_to_audio": False,
                "pingpong": False,
                "save_output": True,
                "images": ["54", 0],
                "audio": ["38", 0]
            },
            "class_type": "VHS_VideoCombine",
            "_meta": {"title": "Video Combine 🎥🅥🅗🅢"}
        },
        "60": {
            "inputs": {
                "model_name": "Wan2_1_VAE_bf16.safetensors",
                "precision": "bf16"
            },
            "class_type": "WanVideoVAELoader",
            "_meta": {"title": "WanVideo VAE Loader"}
        },
        "61": {
            "inputs": {"model": "Wan2_1-InfiniTetalk-Single_fp16.safetensors"},
            "class_type": "MultiTalkModelLoader",
            "_meta": {"title": "Multi/InfiniteTalk Model Loader"}
        }
    }
    
    return prompt


# ==================== Index-TTS2 语音生成 ====================
def build_tts_prompt(text: str, ref_audio_filename: str, output_prefix: str) -> dict:
    """
    构建 Index-TTS2 的 ComfyUI prompt
    基于 api/Index TTS2-API.json 的格式
    
    Args:
        text: 要合成的文本
        ref_audio_filename: 参考音频文件名（已上传到 ComfyUI input 目录）
        output_prefix: 输出文件前缀
    
    Returns:
        ComfyUI prompt 字典
    """
    prompt = {
        # String 节点 - 情绪向量
        "122": {
            "inputs": {
                "String": "[0, 0, 0, 0.05, 0, 0.15, 0, 0]"
            },
            "class_type": "String",
            "_meta": {"title": "String"}
        },
        # LoadAudio 节点 - 加载参考音频
        "136": {
            "inputs": {
                "audio": ref_audio_filename
            },
            "class_type": "LoadAudio",
            "_meta": {"title": "加载音频"}
        },
        # AudioSeparation 节点 - 分离人声
        "137": {
            "inputs": {
                "chunk_fade_shape": "linear",
                "chunk_length": 10,
                "chunk_overlap": 0.1,
                "audio": ["136", 0]
            },
            "class_type": "AudioSeparation",
            "_meta": {"title": "AudioSeparation"}
        },
        # Text Multiline 节点 - 输入文本
        "140": {
            "inputs": {
                "text": text
            },
            "class_type": "Text Multiline",
            "_meta": {"title": "Text Multiline"}
        },
        # SaveAudio 节点 - 保存音频
        "141": {
            "inputs": {
                "filename_prefix": output_prefix,
                "audio": ["145", 0]
            },
            "class_type": "SaveAudio",
            "_meta": {"title": "保存音频"}
        },
        # IndexTTS2Run 节点 - 核心 TTS 节点
        "145": {
            "inputs": {
                "text": ["140", 0],
                "top_k": 30,
                "top_p": 0.8,
                "temperature": 0.8,
                "num_beams": 3,
                "max_mel_tokens": 1500,
                "max_text_tokens_per_sentence": 120,
                "custom_cuda_kernel": False,
                "deepspeed": True,
                "unload_model": True,
                "emo_alpha": 1,
                "emo_vector": "",
                "use_emo_text": False,
                "emo_text": ["122", 0],
                "use_random": False,
                "emo_alpha_s2": 1,
                "emo_vector_s2": "",
                "use_emo_text_s2": False,
                "emo_text_s2": "",
                "use_random_s2": False,
                "audio": ["137", 3]
            },
            "class_type": "IndexTTS2Run",
            "_meta": {"title": "IndexTTS2 Run"}
        }
    }
    
    return prompt


# ==================== API 端点 ====================
@app.get("/")
async def root():
    """API 根路径"""
    return {
        "message": "数字人长视频生产 API",
        "endpoints": {
            "/tts": "生成 TTS 语音",
            "/characters": "获取可用人物列表",
            "/upload_ref_audio": "上传参考音频到 ComfyUI"
        }
    }


@app.get("/characters")
async def get_characters():
    """获取可用的人物列表"""
    characters = []
    for name in VOICE_CONFIG.keys():
        characters.append({
            "name": name,
            "voice": VOICE_CONFIG.get(name),
            "images": IMAGE_CONFIG.get(name, [])
        })
    return {"characters": characters}


@app.post("/upload_ref_audio/{character}")
async def upload_ref_audio(character: str):
    """
    上传指定人物的参考音频到 ComfyUI
    """
    if character not in VOICE_CONFIG:
        raise HTTPException(status_code=404, detail=f"未找到人物: {character}")
    
    audio_filename = VOICE_CONFIG[character]
    local_path = os.path.join(REF_AUDIO_DIR, audio_filename)
    
    if not os.path.exists(local_path):
        raise HTTPException(status_code=404, detail=f"参考音频文件不存在: {local_path}")
    
    try:
        uploaded_name = upload_file_to_comfyui(local_path)
        return {
            "success": True,
            "character": character,
            "uploaded_filename": uploaded_name
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload_all_ref_audio")
async def upload_all_ref_audio():
    """上传所有参考音频到 ComfyUI"""
    results = []
    for character, audio_filename in VOICE_CONFIG.items():
        local_path = os.path.join(REF_AUDIO_DIR, audio_filename)
        if os.path.exists(local_path):
            try:
                uploaded_name = upload_file_to_comfyui(local_path)
                results.append({
                    "character": character,
                    "success": True,
                    "uploaded_filename": uploaded_name
                })
            except Exception as e:
                results.append({
                    "character": character,
                    "success": False,
                    "error": str(e)
                })
        else:
            results.append({
                "character": character,
                "success": False,
                "error": f"文件不存在: {local_path}"
            })
    
    return {"results": results}


@app.post("/tts")
async def generate_tts(request: TTSRequest):
    """
    使用 Index-TTS2 生成语音
    
    - **text**: 要合成的文本
    - **character**: 人物名称（中国女1, 中国女2, 中国男1, 美国男1）
    - **output_filename**: 可选，输出文件名前缀
    """
    if request.character not in VOICE_CONFIG:
        raise HTTPException(status_code=404, detail=f"未找到人物: {request.character}")
    
    # 参考音频文件名
    ref_audio_filename = VOICE_CONFIG[request.character]
    
    # 输出文件前缀
    if request.output_filename:
        output_prefix = f"audio/{request.output_filename}"
    else:
        timestamp = int(time.time() * 1000)
        output_prefix = f"audio/tts_{request.character}_{timestamp}"
    
    # 构建 prompt
    prompt = build_tts_prompt(
        text=request.text,
        ref_audio_filename=ref_audio_filename,
        output_prefix=output_prefix
    )
    
    try:
        # 提交工作流
        prompt_id = queue_prompt(prompt)
        
        # 等待完成
        outputs = wait_for_completion(prompt_id, timeout=300)
        
        # 获取输出文件
        audio_files = get_output_files(outputs, "141")
        
        return {
            "success": True,
            "prompt_id": prompt_id,
            "character": request.character,
            "text": request.text,
            "output_files": audio_files
        }
    
    except Exception as e:
        logger.error(f"TTS 生成失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/tts/async")
async def generate_tts_async(request: TTSRequest):
    """
    异步生成 TTS 语音（不等待完成）
    """
    if request.character not in VOICE_CONFIG:
        raise HTTPException(status_code=404, detail=f"未找到人物: {request.character}")
    
    ref_audio_filename = VOICE_CONFIG[request.character]
    
    if request.output_filename:
        output_prefix = f"audio/{request.output_filename}"
    else:
        timestamp = int(time.time() * 1000)
        output_prefix = f"audio/tts_{request.character}_{timestamp}"
    
    prompt = build_tts_prompt(
        text=request.text,
        ref_audio_filename=ref_audio_filename,
        output_prefix=output_prefix
    )
    
    try:
        prompt_id = queue_prompt(prompt)
        
        return {
            "success": True,
            "prompt_id": prompt_id,
            "character": request.character,
            "text": request.text,
            "output_prefix": output_prefix,
            "message": "任务已提交，请使用 /status/{prompt_id} 查询状态"
        }
    
    except Exception as e:
        logger.error(f"TTS 任务提交失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/status/{prompt_id}")
async def get_status(prompt_id: str):
    """查询工作流执行状态"""
    try:
        response = requests.get(f"{COMFYUI_API_URL}/history/{prompt_id}")
        if response.status_code == 200:
            history = response.json()
            if prompt_id in history:
                return {
                    "prompt_id": prompt_id,
                    "status": "completed",
                    "outputs": history[prompt_id].get('outputs', {})
                }
            else:
                return {
                    "prompt_id": prompt_id,
                    "status": "pending"
                }
        else:
            return {
                "prompt_id": prompt_id,
                "status": "unknown",
                "error": response.text
            }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health_check():
    """健康检查"""
    try:
        response = requests.get(f"{COMFYUI_API_URL}/system_stats", timeout=5)
        comfyui_status = "online" if response.status_code == 200 else "offline"
    except:
        comfyui_status = "offline"
    
    return {
        "status": "ok",
        "comfyui": comfyui_status,
        "comfyui_server": COMFYUI_SERVER
    }


# ==================== 数字人视频 API ====================
class DigitalHumanRequest(BaseModel):
    """数字人视频生成请求"""
    audio_filename: str  # 音频文件名（ComfyUI input 目录下）
    image_filename: str  # 图片文件名（ComfyUI input 目录下）
    output_name: Optional[str] = None  # 输出文件名前缀
    video_duration: Optional[str] = "0:25"  # 视频时长
    width: Optional[int] = 480
    height: Optional[int] = 832


class FullPipelineRequest(BaseModel):
    """完整流程请求：文本 -> 语音 -> 数字人视频"""
    text: str  # 要合成的文本
    character: str  # 人物名称
    image_style: Optional[str] = None  # 图片风格，如 "正坐"


@app.post("/upload_image/{character}")
async def upload_character_image(character: str, style: Optional[str] = None):
    """
    上传指定人物的首帧图片到 ComfyUI
    
    - **character**: 人物名称
    - **style**: 可选，图片风格关键词，如 "正坐"、"侧坐"
    """
    if character not in IMAGE_CONFIG:
        raise HTTPException(status_code=404, detail=f"未找到人物: {character}")
    
    images = IMAGE_CONFIG[character]
    
    # 如果指定了风格，筛选匹配的图片
    if style:
        matching = [img for img in images if style in img]
        if matching:
            image_filename = matching[0]
        else:
            image_filename = images[0]
    else:
        image_filename = images[0]
    
    local_path = os.path.join(INIT_IMAGE_DIR, image_filename)
    
    if not os.path.exists(local_path):
        raise HTTPException(status_code=404, detail=f"图片文件不存在: {local_path}")
    
    try:
        uploaded_name = upload_file_to_comfyui(local_path)
        return {
            "success": True,
            "character": character,
            "style": style,
            "uploaded_filename": uploaded_name
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/digital_human")
async def generate_digital_human(request: DigitalHumanRequest):
    """
    生成数字人视频
    
    - **audio_filename**: 音频文件名（需已上传到 ComfyUI）
    - **image_filename**: 图片文件名（需已上传到 ComfyUI）
    - **output_name**: 可选，输出文件名前缀
    - **video_duration**: 可选，视频时长，格式 "分:秒"，默认 "0:25"
    """
    if request.output_name:
        output_prefix = request.output_name
    else:
        timestamp = int(time.time() * 1000)
        output_prefix = f"digital_human_{timestamp}"
    
    prompt = build_digital_human_prompt(
        image_filename=request.image_filename,
        audio_filename=request.audio_filename,
        output_prefix=output_prefix,
        video_duration=request.video_duration,
        width=request.width,
        height=request.height
    )
    
    try:
        prompt_id = queue_prompt(prompt)
        
        return {
            "success": True,
            "prompt_id": prompt_id,
            "output_prefix": output_prefix,
            "message": "数字人视频生成任务已提交，请使用 /status/{prompt_id} 查询状态"
        }
    
    except Exception as e:
        logger.error(f"数字人视频生成失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/full_pipeline")
async def full_pipeline(request: FullPipelineRequest):
    """
    完整流程：文本 -> TTS 语音 -> 数字人视频
    
    - **text**: 要合成的文本
    - **character**: 人物名称
    - **image_style**: 可选，图片风格
    """
    if request.character not in VOICE_CONFIG:
        raise HTTPException(status_code=404, detail=f"未找到人物: {request.character}")
    
    if request.character not in IMAGE_CONFIG:
        raise HTTPException(status_code=404, detail=f"未找到人物图片: {request.character}")
    
    timestamp = int(time.time() * 1000)
    
    # 1. 上传人物图片
    images = IMAGE_CONFIG[request.character]
    if request.image_style:
        matching = [img for img in images if request.image_style in img]
        image_filename = matching[0] if matching else images[0]
    else:
        image_filename = images[0]
    
    local_image_path = os.path.join(INIT_IMAGE_DIR, image_filename)
    if not os.path.exists(local_image_path):
        raise HTTPException(status_code=404, detail=f"图片文件不存在: {local_image_path}")
    
    try:
        uploaded_image = upload_file_to_comfyui(local_image_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"上传图片失败: {e}")
    
    # 2. 生成 TTS 语音
    ref_audio_filename = VOICE_CONFIG[request.character]
    tts_output_prefix = f"audio/tts_{request.character}_{timestamp}"
    
    tts_prompt = build_tts_prompt(
        text=request.text,
        ref_audio_filename=ref_audio_filename,
        output_prefix=tts_output_prefix
    )
    
    try:
        tts_prompt_id = queue_prompt(tts_prompt)
        logger.info(f"TTS 任务已提交: {tts_prompt_id}")
        
        # 等待 TTS 完成
        logger.info("开始等待 TTS 任务完成...")
        tts_outputs = wait_for_completion(tts_prompt_id, timeout=300)
        logger.info(f"TTS 输出: {tts_outputs}")
        
        tts_files = get_output_files(tts_outputs, "141")
        logger.info(f"TTS 文件列表: {tts_files}")
        
        if not tts_files:
            raise Exception("TTS 生成失败，未获取到音频文件")
        
        tts_audio_info = tts_files[0]
        tts_audio_filename = tts_audio_info.get('filename')
        tts_audio_subfolder = tts_audio_info.get('subfolder', '')
        
        logger.info(f"TTS 完成: {tts_audio_filename}")
        
        # 下载音频到本地
        local_audio_path = os.path.join(OUTPUT_AUDIO_DIR, tts_audio_filename)
        logger.info(f"开始下载音频到: {local_audio_path}")
        download_file_from_comfyui(
            filename=tts_audio_filename,
            subfolder=tts_audio_subfolder,
            file_type="output",
            local_path=local_audio_path
        )
        logger.info(f"音频下载完成: {local_audio_path}")
        
    except Exception as e:
        logger.error(f"TTS 生成过程出错: {e}")
        import traceback
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"TTS 生成失败: {e}")
    
    # 3. 将音频上传回 ComfyUI input（用于数字人视频生成）
    try:
        uploaded_audio = upload_file_to_comfyui(local_audio_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"上传音频失败: {e}")
    
    # 4. 生成数字人视频
    video_output_prefix = f"digital_human_{request.character}_{timestamp}"
    
    video_prompt = build_digital_human_prompt(
        image_filename=uploaded_image,
        audio_filename=uploaded_audio,
        output_prefix=video_output_prefix,
        video_duration="0:25"
    )
    
    try:
        video_prompt_id = queue_prompt(video_prompt)
        logger.info(f"数字人视频任务已提交: {video_prompt_id}")
        
        return {
            "success": True,
            "tts_prompt_id": tts_prompt_id,
            "video_prompt_id": video_prompt_id,
            "character": request.character,
            "text": request.text,
            "local_audio_path": local_audio_path,
            "video_output_prefix": video_output_prefix,
            "message": "完整流程已启动，数字人视频正在生成中"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"数字人视频生成失败: {e}")


@app.get("/download/{prompt_id}")
async def download_output(prompt_id: str, node_id: str = "141"):
    """
    下载指定任务的输出文件到本地
    
    - **prompt_id**: 任务 ID
    - **node_id**: 节点 ID，默认 "141"（音频输出节点）
    """
    try:
        response = requests.get(f"{COMFYUI_API_URL}/history/{prompt_id}")
        if response.status_code != 200:
            raise HTTPException(status_code=404, detail="任务不存在")
        
        history = response.json()
        if prompt_id not in history:
            raise HTTPException(status_code=404, detail="任务未完成")
        
        outputs = history[prompt_id].get('outputs', {})
        files = get_output_files(outputs, node_id)
        
        if not files:
            raise HTTPException(status_code=404, detail="未找到输出文件")
        
        downloaded = []
        for file_info in files:
            filename = file_info.get('filename')
            subfolder = file_info.get('subfolder', '')
            file_type = file_info.get('type', 'output')
            
            local_path = os.path.join(OUTPUT_AUDIO_DIR, filename)
            download_file_from_comfyui(filename, subfolder, file_type, local_path)
            downloaded.append(local_path)
        
        return {
            "success": True,
            "downloaded_files": downloaded
        }
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ==================== DeepSeek API ====================
try:
    from deepseek_api import (
        translate_and_rewrite,
        split_script,
        split_and_translate,
        resplit_segment,
        DEEPSEEK_API_KEY
    )
    DEEPSEEK_AVAILABLE = bool(DEEPSEEK_API_KEY)
except ImportError:
    DEEPSEEK_AVAILABLE = False
    logger.warning("DeepSeek API 模块未加载")


class TranslateRequest(BaseModel):
    """翻译请求"""
    text: str
    source_lang: Optional[str] = "auto"  # auto, chinese, english


class SplitScriptRequest(BaseModel):
    """文本分段请求"""
    text: str
    language: Optional[str] = "chinese"  # chinese, english
    max_chars: Optional[int] = None
    mode: Optional[str] = "relaxed"  # strict(首尾帧≤26s), relaxed(仅首帧≤30s)
    method: Optional[str] = "local"  # local=本地标点分段, deepseek=AI分段


class LongVideoRequest(BaseModel):
    """长视频生成请求"""
    text: str  # 长文本
    character: str  # 人物名称
    language: Optional[str] = "chinese"  # 语言
    image_style: Optional[str] = None  # 图片风格
    frame_mode: Optional[str] = "continuous"  # 首帧模式: "fixed"=固定首帧, "continuous"=连续尾帧
    segment_mode: Optional[str] = "relaxed"  # 分段模式: "relaxed"=宽松(≤30s), "strict"=严格(≤26s)
    segment_method: Optional[str] = "local"  # 分段方法: "local"=本地标点, "deepseek"=AI分段
    enable_retry: Optional[bool] = True  # 是否启用超时重试


@app.post("/translate")
async def translate_text(request: TranslateRequest):
    """
    翻译并重写为口播风格
    
    - **text**: 原始文本
    - **source_lang**: 源语言 (auto/chinese/english)
    """
    if not DEEPSEEK_AVAILABLE:
        raise HTTPException(status_code=503, detail="DeepSeek API 未配置，请设置 DEEPSEEK_API_KEY 环境变量")
    
    try:
        result = translate_and_rewrite(request.text, request.source_lang)
        return {
            "success": True,
            "result": result
        }
    except Exception as e:
        logger.error(f"翻译失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/split_script")
async def split_script_api(request: SplitScriptRequest):
    """
    将长文本智能分段
    
    - **text**: 长文本
    - **language**: 语言 (chinese/english)
    - **max_chars**: 每段最大字符数（可选）
    - **method**: 分段方法 (local=本地标点分段, deepseek=AI分段)
    """
    from deepseek_api import split_by_punctuation
    
    # 根据模式确定字数上限和时长上限
    if request.max_chars:
        max_chars = request.max_chars
    elif request.mode == "strict":
        max_chars = 100  # 严格模式
    else:
        max_chars = 120  # 宽松模式
    
    # 时长限制：严格模式 24s（首尾帧），宽松模式 28s（直接拼接）
    max_duration = 24.0 if request.mode == "strict" else 28.0
    
    try:
        if request.method == "local":
            # 本地标点分段（推荐，更可靠）
            segments = split_by_punctuation(request.text, max_chars, request.language, max_duration)
        else:
            # DeepSeek AI 分段
            if not DEEPSEEK_AVAILABLE:
                raise HTTPException(status_code=503, detail="DeepSeek API 未配置，请设置 DEEPSEEK_API_KEY 环境变量")
            segments = split_script(request.text, request.language, request.max_chars, request.mode)
        
        return {
            "success": True,
            "method": request.method,
            "mode": request.mode,
            "max_chars": max_chars,
            "max_duration": max_duration,
            "segments": segments,
            "count": len(segments)
        }
    except Exception as e:
        logger.error(f"分段失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/split_and_translate")
async def split_and_translate_api(request: SplitScriptRequest):
    """
    分段并翻译：将长文本分段，同时提供中英双语版本
    
    - **text**: 长文本
    - **language**: 源语言 (chinese/english)
    """
    if not DEEPSEEK_AVAILABLE:
        raise HTTPException(status_code=503, detail="DeepSeek API 未配置，请设置 DEEPSEEK_API_KEY 环境变量")
    
    try:
        segments = split_and_translate(request.text, request.language)
        return {
            "success": True,
            "segments": segments,
            "count": len(segments)
        }
    except Exception as e:
        logger.error(f"分段翻译失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


class ShortenTextRequest(BaseModel):
    """缩短文本请求"""
    text: str  # 原始文本
    target_chars: int  # 目标汉字数
    language: Optional[str] = "chinese"


@app.post("/shorten_text")
async def shorten_text_api(request: ShortenTextRequest):
    """
    缩短超时段落文本，保持核心意思不变
    
    用于处理 TTS 音频超时的情况：
    1. 检测到某段音频超过时长限制
    2. 调用此接口缩短该段文本
    3. 重新生成该段音频（覆盖原文件）
    
    - **text**: 原始超时段落文本
    - **target_chars**: 目标汉字数（根据超时比例计算）
    - **language**: 语言 (chinese/english)
    """
    if not DEEPSEEK_AVAILABLE:
        raise HTTPException(status_code=503, detail="DeepSeek API 未配置")
    
    from deepseek_api import shorten_text, count_chinese_chars, estimate_duration
    
    try:
        original_chars = count_chinese_chars(request.text)
        original_duration = estimate_duration(request.text, request.language)
        
        shortened = shorten_text(request.text, request.target_chars, request.language)
        
        new_chars = count_chinese_chars(shortened)
        new_duration = estimate_duration(shortened, request.language)
        
        return {
            "success": True,
            "original_text": request.text,
            "shortened_text": shortened,
            "original_chars": original_chars,
            "new_chars": new_chars,
            "original_est_duration": round(original_duration, 1),
            "new_est_duration": round(new_duration, 1)
        }
    except Exception as e:
        logger.error(f"文本缩短失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def get_audio_duration(audio_path: str) -> float:
    """获取音频时长（秒）"""
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", audio_path],
            capture_output=True, text=True, encoding='utf-8', errors='ignore'
        )
        return float(result.stdout.strip())
    except Exception as e:
        logger.error(f"获取音频时长失败: {e}")
        return 0


def trim_video_to_audio(video_path: str, audio_duration: float, output_path: str = None) -> str:
    """
    根据音频时长裁剪视频，去掉多余的静音部分
    
    Args:
        video_path: 视频文件路径
        audio_duration: 音频时长（秒）
        output_path: 输出路径（可选，默认覆盖原文件）
    
    Returns:
        裁剪后的视频路径
    """
    try:
        if output_path is None:
            # 临时文件
            temp_path = video_path.replace(".mp4", "_trimmed.mp4")
        else:
            temp_path = output_path
        
        # 使用 ffmpeg 裁剪视频
        result = subprocess.run(
            ["ffmpeg", "-i", video_path, "-t", str(audio_duration),
             "-c", "copy", "-y", temp_path],
            capture_output=True, text=True, encoding='utf-8', errors='ignore'
        )
        
        if result.returncode == 0 and os.path.exists(temp_path):
            # 如果没有指定输出路径，替换原文件
            if output_path is None:
                os.replace(temp_path, video_path)
                logger.info(f"视频已裁剪至 {audio_duration:.2f}s: {video_path}")
                return video_path
            else:
                logger.info(f"视频已裁剪至 {audio_duration:.2f}s: {output_path}")
                return output_path
        else:
            logger.error(f"视频裁剪失败: {result.stderr}")
            return video_path
    except Exception as e:
        logger.error(f"视频裁剪异常: {e}")
        return video_path


def extract_last_frame(video_path: str, output_path: str) -> bool:
    """从视频中提取最后一帧"""
    try:
        # 获取视频时长
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", video_path],
            capture_output=True, text=True, encoding='utf-8', errors='ignore'
        )
        duration = float(result.stdout.strip())
        
        # 提取最后一帧（倒数 0.04 秒）
        seek_time = max(0, duration - 0.04)
        subprocess.run(
            ["ffmpeg", "-ss", str(seek_time), "-i", video_path,
             "-frames:v", "1", "-y", output_path],
            capture_output=True, encoding='utf-8', errors='ignore'
        )
        return os.path.exists(output_path)
    except Exception as e:
        logger.error(f"提取最后一帧失败: {e}")
        return False


def concat_media_files(file_list: List[str], output_path: str) -> bool:
    """拼接媒体文件"""
    try:
        list_file = output_path + ".txt"
        with open(list_file, "w", encoding="utf-8") as f:
            for fp in file_list:
                f.write(f"file '{fp}'\n")
        
        subprocess.run(
            ["ffmpeg", "-f", "concat", "-safe", "0",
             "-i", list_file, "-c", "copy", "-y", output_path],
            capture_output=True, encoding='utf-8', errors='ignore'
        )
        os.remove(list_file)
        return os.path.exists(output_path)
    except Exception as e:
        logger.error(f"拼接文件失败: {e}")
        return False


def mux_audio_video(video_path: str, audio_path: str, output_path: str) -> bool:
    """合并音视频"""
    try:
        subprocess.run(
            ["ffmpeg", "-i", video_path, "-i", audio_path,
             "-map", "0:v", "-map", "1:a",
             "-c:v", "copy", "-c:a", "aac", "-y", output_path],
            capture_output=True, encoding='utf-8', errors='ignore'
        )
        return os.path.exists(output_path)
    except Exception as e:
        logger.error(f"合并音视频失败: {e}")
        return False


@app.post("/long_video")
async def generate_long_video(request: LongVideoRequest, background_tasks: BackgroundTasks):
    """
    生成长视频（异步）
    
    流程：
    1. DeepSeek 分段文本
    2. 逐段生成 TTS 音频
    3. 逐段生成数字人视频（首尾帧连续）
    4. 拼接成长视频
    
    - **text**: 长文本
    - **character**: 人物名称
    - **language**: 语言 (chinese/english)
    - **image_style**: 图片风格（可选）
    """
    if not DEEPSEEK_AVAILABLE:
        raise HTTPException(status_code=503, detail="DeepSeek API 未配置")
    
    if request.character not in VOICE_CONFIG:
        raise HTTPException(status_code=404, detail=f"未找到人物: {request.character}")
    
    if request.character not in IMAGE_CONFIG:
        raise HTTPException(status_code=404, detail=f"未找到人物图片: {request.character}")
    
    # 生成任务 ID：日期时间前缀 + 人物名
    # 格式：YYMMDDHHMM-人物名，如 2512311619-中国女1
    from datetime import datetime
    dt_prefix = datetime.now().strftime("%y%m%d%H%M")
    task_id = f"{dt_prefix}-{request.character}"
    timestamp = int(time.time())
    
    # 创建任务目录
    task_dir = os.path.join(OUTPUT_DIR, task_id)
    os.makedirs(task_dir, exist_ok=True)
    
    # 保存任务信息
    task_info = {
        "task_id": task_id,
        "prefix": dt_prefix,  # 文件名前缀
        "status": "pending",
        "character": request.character,
        "language": request.language,
        "text": request.text,
        "created_at": timestamp,
        "segments": [],
        "progress": 0
    }
    
    task_file = os.path.join(task_dir, "task.json")
    with open(task_file, "w", encoding="utf-8") as f:
        json.dump(task_info, f, ensure_ascii=False, indent=2)
    
    # 后台执行长视频生成
    background_tasks.add_task(
        process_long_video_task,
        task_id, task_dir, request.text, request.character,
        request.language, request.image_style, request.frame_mode,
        request.segment_mode, request.segment_method, request.enable_retry
    )
    
    return {
        "success": True,
        "task_id": task_id,
        "message": "长视频生成任务已提交，请使用 /long_video/status/{task_id} 查询进度"
    }


async def process_long_video_task(
    task_id: str, task_dir: str, text: str, character: str,
    language: str, image_style: str, frame_mode: str = "continuous",
    segment_mode: str = "relaxed", segment_method: str = "local", enable_retry: bool = True
):
    """
    后台处理长视频生成任务
    
    流程优化：先跑完所有音频，再逐个生成视频
    1. 分段文本
    2. 批量生成所有 TTS 音频（快速，可验证分段效果）
    3. 逐个生成数字人视频（耗时）
    4. 裁剪视频至音频时长（去掉多余静音部分）
    5. 拼接最终视频
    
    首帧模式 (frame_mode):
    - "fixed": 固定首帧，每段使用相同的初始图片
    - "continuous": 连续尾帧，使用上一段最后一帧作为下一段首帧
    """
    task_file = os.path.join(task_dir, "task.json")
    
    def update_task(updates: dict):
        with open(task_file, "r", encoding="utf-8") as f:
            task_info = json.load(f)
        task_info.update(updates)
        with open(task_file, "w", encoding="utf-8") as f:
            json.dump(task_info, f, ensure_ascii=False, indent=2)
    
    # 根据模式设置时长上限
    # strict: 最终限制 26s，预估限制 24s
    # relaxed: 最终限制 30s，预估限制 28s
    max_duration = 26 if segment_mode == "strict" else 30
    max_chars = 100 if segment_mode == "strict" else 120
    est_max_duration = 24.0 if segment_mode == "strict" else 28.0
    
    try:
        # ==================== 阶段 1: 分段文本 ====================
        update_task({"status": "splitting", "progress": 5})
        logger.info(f"[{task_id}] 阶段 1: 开始分段文本 (模式={segment_mode}, 方法={segment_method})...")
        
        if segment_method == "local":
            # 使用本地标点分段（推荐）
            from deepseek_api import split_by_punctuation
            segments = split_by_punctuation(text, max_chars, language, est_max_duration)
        else:
            # 使用 DeepSeek AI 分段
            segments = split_script(text, language, max_chars, segment_mode)
        
        update_task({"segments": segments, "segment_mode": segment_mode, "max_duration": max_duration, "progress": 10})
        logger.info(f"[{task_id}] 文本分段完成，共 {len(segments)} 段")
        
        # ==================== 阶段 2: 批量生成 TTS 音频 ====================
        update_task({"status": "generating_audio", "progress": 15})
        logger.info(f"[{task_id}] 阶段 2: 开始批量生成 TTS 音频...")
        
        audio_files = []
        audio_durations = []  # 保存每段音频时长
        ref_audio = VOICE_CONFIG[character]
        
        for i, seg in enumerate(segments):
            seg_id = seg["id"]
            seg_text = seg["text"]
            progress = 15 + int(25 * (i / len(segments)))  # 15-40%
            
            update_task({
                "status": f"generating_audio_{seg_id}",
                "progress": progress,
                "current_segment": seg_id
            })
            
            logger.info(f"[{task_id}] 生成音频 {seg_id}/{len(segments)}: {seg_text[:30]}...")
            
            # 生成 TTS 音频
            tts_output_prefix = f"seg_{seg_id}"
            tts_prompt = build_tts_prompt(
                text=seg_text,
                ref_audio_filename=ref_audio,
                output_prefix=tts_output_prefix
            )
            
            tts_prompt_id = queue_prompt(tts_prompt)
            tts_outputs = wait_for_completion(tts_prompt_id, timeout=300)
            tts_files = get_output_files(tts_outputs, "141")
            
            if not tts_files:
                raise Exception(f"段 {seg_id} TTS 生成失败")
            
            # 下载音频（使用新命名格式：前缀_seg_N）
            audio_info = tts_files[0]
            audio_filename = audio_info.get('filename')
            # 从 task_id 提取前缀（如 2512311619-中国女1）
            file_prefix = task_id
            local_audio = os.path.join(task_dir, f"{file_prefix}_seg_{seg_id}.flac")
            download_file_from_comfyui(
                audio_filename,
                audio_info.get('subfolder', ''),
                "output",
                local_audio
            )
            audio_files.append(local_audio)
            
            # 检查音频时长
            duration = get_audio_duration(local_audio)
            logger.info(f"[{task_id}] 段 {seg_id} 音频时长: {duration:.2f}s")
            
            # 超时重试逻辑
            if duration > max_duration and enable_retry:
                logger.warning(f"[{task_id}] 段 {seg_id} 音频超过 {max_duration}s，尝试缩短文本重新生成...")
                
                # 计算目标字数
                from deepseek_api import shorten_text, count_chinese_chars
                current_chars = count_chinese_chars(seg_text)
                ratio = (max_duration - 2) / duration  # 留 2s 余量
                target_chars = int(current_chars * ratio * 0.90)
                
                logger.info(f"[{task_id}] 段 {seg_id} 原文 {current_chars} 字 → 目标 {target_chars} 字")
                
                # 调用缩短 API
                shortened_text = shorten_text(seg_text, target_chars, language)
                new_chars = count_chinese_chars(shortened_text)
                logger.info(f"[{task_id}] 段 {seg_id} 缩短后 {new_chars} 字")
                
                # 重新生成音频
                retry_prompt = build_tts_prompt(
                    text=shortened_text,
                    ref_audio_filename=ref_audio,
                    output_prefix=f"seg_{seg_id}_retry"
                )
                retry_prompt_id = queue_prompt(retry_prompt)
                retry_outputs = wait_for_completion(retry_prompt_id, timeout=300)
                retry_files = get_output_files(retry_outputs, "141")
                
                if retry_files:
                    retry_audio_info = retry_files[0]
                    download_file_from_comfyui(
                        retry_audio_info.get('filename'),
                        retry_audio_info.get('subfolder', ''),
                        "output",
                        local_audio  # 覆盖原文件
                    )
                    new_duration = get_audio_duration(local_audio)
                    
                    if new_duration <= max_duration:
                        logger.info(f"[{task_id}] 段 {seg_id} 重试成功！新时长: {new_duration:.2f}s")
                        duration = new_duration
                        seg["text"] = shortened_text  # 更新段落文本
                    else:
                        logger.warning(f"[{task_id}] 段 {seg_id} 重试后仍超时 ({new_duration:.2f}s)，接受该段落")
                        if new_duration < duration:
                            duration = new_duration
                            seg["text"] = shortened_text
            
            audio_durations.append(duration)
        
        logger.info(f"[{task_id}] 所有音频生成完成，共 {len(audio_files)} 个")
        
        # ==================== 阶段 3: 逐个生成数字人视频 ====================
        update_task({"status": "generating_video", "progress": 40})
        logger.info(f"[{task_id}] 阶段 3: 开始逐个生成数字人视频...")
        
        # 准备首帧图片
        images = IMAGE_CONFIG[character]
        if image_style:
            matching = [img for img in images if image_style in img]
            init_image_name = matching[0] if matching else images[0]
        else:
            init_image_name = images[0]
        
        local_init_image = os.path.join(INIT_IMAGE_DIR, init_image_name)
        current_init_image = local_init_image
        
        video_files = []
        
        for i, seg in enumerate(segments):
            seg_id = seg["id"]
            duration = audio_durations[i]
            local_audio = audio_files[i]
            progress = 40 + int(50 * (i / len(segments)))  # 40-90%
            
            update_task({
                "status": f"generating_video_{seg_id}",
                "progress": progress,
                "current_segment": seg_id
            })
            
            logger.info(f"[{task_id}] 生成视频 {seg_id}/{len(segments)} (音频 {duration:.2f}s)...")
            
            # 保存当前段的首帧图（用于记录和调试）
            init_frame_path = os.path.join(task_dir, f"{task_id}_init_frame_{seg_id}.png")
            import shutil
            shutil.copy(current_init_image, init_frame_path)
            logger.info(f"[{task_id}] 段 {seg_id} 首帧图已保存: {init_frame_path}")
            
            # 上传首帧图片
            uploaded_image = upload_file_to_comfyui(current_init_image)
            
            # 上传音频
            uploaded_audio = upload_file_to_comfyui(local_audio)
            
            # 生成数字人视频（视频时长 = 音频时长 + 1 秒缓冲）
            video_output_prefix = f"seg_{seg_id}"
            # 使用精确的音频时长（向上取整 1 秒作为缓冲）
            video_duration_sec = min(int(duration) + 1, 25)
            video_prompt = build_digital_human_prompt(
                image_filename=uploaded_image,
                audio_filename=uploaded_audio,
                output_prefix=video_output_prefix,
                video_duration=format_duration(video_duration_sec)
            )
            
            video_prompt_id = queue_prompt(video_prompt)
            logger.info(f"[{task_id}] 段 {seg_id} 视频任务已提交: {video_prompt_id}")
            video_outputs = wait_for_completion(video_prompt_id, timeout=3600)
            
            # 获取视频文件
            video_node_id, video_files_info = find_video_output(video_outputs)
            if video_node_id:
                logger.info(f"[{task_id}] 段 {seg_id} 找到视频输出节点: {video_node_id}")
            
            if video_files_info:
                video_info = video_files_info[0]
                video_filename = video_info.get('filename')
                # 使用新命名格式
                local_video = os.path.join(task_dir, f"{task_id}_seg_{seg_id}.mp4")
                download_file_from_comfyui(
                    video_filename,
                    video_info.get('subfolder', ''),
                    "output",
                    local_video
                )
                
                # 根据音频时长裁剪视频（去掉多余的静音部分）
                trim_video_to_audio(local_video, duration)
                video_files.append(local_video)
                
                # 根据 frame_mode 决定下一段的首帧
                if frame_mode == "continuous" and i < len(segments) - 1:
                    # 连续模式：提取最后一帧作为下一段的首帧
                    # 注意：不单独保存 last_frame，因为下一段的 init_frame 就是这一帧
                    temp_last_frame = os.path.join(task_dir, f"_temp_last_frame.png")
                    if extract_last_frame(local_video, temp_last_frame):
                        current_init_image = temp_last_frame
                        logger.info(f"[{task_id}] 段 {seg_id} 最后一帧已提取，将用于下一段首帧")
                # fixed 模式：不更新 current_init_image，每段使用相同的初始图片
            else:
                logger.error(f"[{task_id}] 段 {seg_id} 视频生成失败")
        
        # 4. 拼接
        update_task({"status": "concatenating", "progress": 90})
        logger.info(f"[{task_id}] 开始拼接...")
        
        # 使用新命名格式
        final_audio = os.path.join(task_dir, f"{task_id}_final_audio.wav")
        final_video = os.path.join(task_dir, f"{task_id}_final_video.mp4")
        final_output = os.path.join(task_dir, f"{task_id}_final.mp4")
        
        # 拼接音频
        if len(audio_files) > 1:
            concat_media_files(audio_files, final_audio)
        else:
            import shutil
            shutil.copy(audio_files[0], final_audio)
        
        # 拼接视频
        if len(video_files) > 1:
            concat_media_files(video_files, final_video)
        elif video_files:
            import shutil
            shutil.copy(video_files[0], final_video)
        
        # 合并音视频
        if os.path.exists(final_video) and os.path.exists(final_audio):
            mux_audio_video(final_video, final_audio, final_output)
        
        update_task({
            "status": "completed",
            "progress": 100,
            "output_file": final_output if os.path.exists(final_output) else None,
            "audio_files": audio_files,
            "video_files": video_files
        })
        
        logger.info(f"[{task_id}] 长视频生成完成: {final_output}")
        
    except Exception as e:
        logger.error(f"[{task_id}] 长视频生成失败: {e}")
        import traceback
        logger.error(traceback.format_exc())
        update_task({
            "status": "failed",
            "error": str(e)
        })


@app.get("/long_video/status/{task_id}")
async def get_long_video_status(task_id: str):
    """查询长视频生成任务状态"""
    task_dir = os.path.join(OUTPUT_DIR, f"task_{task_id}")
    task_file = os.path.join(task_dir, "task.json")
    
    if not os.path.exists(task_file):
        raise HTTPException(status_code=404, detail="任务不存在")
    
    with open(task_file, "r", encoding="utf-8") as f:
        task_info = json.load(f)
    
    return task_info


# ==================== 启动 ====================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
