
import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "diffusers", "transformers", "accelerate", "bitsandbytes"])

import torch
from diffusers import WanPipeline, AutoencoderKLWan, WanTransformer3DModel, UniPCMultistepScheduler
from diffusers.utils import export_to_video
from transformers import UMT5EncoderModel, AutoTokenizer, BitsAndBytesConfig

REPO = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
text_encoder = UMT5EncoderModel.from_pretrained(
    REPO, subfolder="text_encoder", torch_dtype=torch.float16,
    quantization_config=BitsAndBytesConfig(load_in_8bit=True), device_map="cuda",
)
transformer = WanTransformer3DModel.from_pretrained(
    REPO, subfolder="transformer", torch_dtype=torch.float16, device_map="cuda",
)
vae = AutoencoderKLWan.from_pretrained(
    REPO, subfolder="vae", torch_dtype=torch.float16, device_map="cuda",
)
pipe = WanPipeline(
    transformer=transformer,
    vae=vae,
    text_encoder=text_encoder,
    tokenizer=AutoTokenizer.from_pretrained(REPO, subfolder="tokenizer"),
    scheduler=UniPCMultistepScheduler.from_pretrained(REPO, subfolder="scheduler"),
)
pipe.vae.enable_tiling()

prompt = (
    "A cute 3D animated dog wearing a red plaid shirt walks out of a turquoise gate "
    "covered in pink bougainvillea flowers in a sunny Vietnamese alley, "
    "a white duck waddles beside him, warm golden sunlight, "
    "Pixar style animation, camera slowly tracking forward"
)

video = pipe(
    prompt,
    height=480,
    width=832,
    num_frames=25,
    num_inference_steps=25,
    guidance_scale=5.0,
).frames[0]

export_to_video(video, "phim_ai.mp4", fps=16)
print("DONE phim_ai.mp4")

from IPython.display import Video
Video('phim_ai.mp4', embed=True)
