import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "diffusers", "transformers", "accelerate"])

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
from diffusers import AnimateDiffPipeline, MotionAdapter, EulerDiscreteScheduler
from diffusers.utils import export_to_video

BASE = "Lykon/dreamshaper-8"
adapter = MotionAdapter.from_pretrained(
    "guoyww/animatediff-motion-adapter-v1-5-2", torch_dtype=torch.float16
)
adapter.to("cuda")
pipe = AnimateDiffPipeline.from_pretrained(
    BASE, motion_adapter=adapter,
    torch_dtype=torch.float16, device_map="cuda",
)
pipe.to("cuda")
pipe.vae.enable_slicing()

prompt = (
    "3D Pixar style animation render, a cute small dog wearing a red plaid shirt "
    "walks out of a turquoise gate covered in pink bougainvillea flowers in a sunny "
    "Vietnamese alley, a white duck waddles beside him, warm golden sunlight, "
    "cinematic tracking shot, adorable animated movie"
)
negative = (
    "worst quality, low quality, blurry, deformed, distorted face, watermark, text, "
    "oversaturated, noisy, static, morphing, duplicate"
)

frames = pipe(
    prompt,
    negative_prompt=negative,
    num_frames=32,
    guidance_scale=7.5,
    num_inference_steps=25,
    generator=torch.Generator(device="cuda").manual_seed(42),
).frames[0]

export_to_video(frames, "phim_ai.mp4", fps=12)
print("DONE phim_ai.mp4")
