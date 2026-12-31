import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "diffusers", "transformers", "accelerate"])

import torch
from diffusers import AnimateDiffPipeline, MotionAdapter
from diffusers.utils import export_to_video

BASE = "Lykon/dreamshaper-8"
adapter = MotionAdapter.from_pretrained(
    "guoyww/animatediff-motion-adapter-v1-5-2", torch_dtype=torch.float16
)
pipe = AnimateDiffPipeline.from_pretrained(
    BASE, motion_adapter=adapter,
    torch_dtype=torch.float16, device_map="cuda",
)
for _name, _comp in pipe.components.items():
    try:
        _comp.to("cuda")
    except Exception as _e:
        print("skip move", _name, _e)
import torch as _t
_t.cuda.empty_cache()

negative = (
    "worst quality, low quality, blurry, deformed, distorted face, watermark, text, "
    "oversaturated, noisy, static, morphing, duplicate"
)

scenes = [
    (
        "Wide establishing shot, 3D Pixar style animation, a sunny Vietnamese alley "
        "with pink bougainvillea flowers and a turquoise gate, a cute dog in a red "
        "plaid shirt walks out of the gate, warm golden sunlight, cinematic camera "
        "tracking forward",
        42,
    ),
    (
        "Close-up 3D Pixar style animation, a cute dog wearing a red plaid shirt "
        "happily walking toward camera on a sunny alley sidewalk, pink bougainvillea "
        "petals falling, joyful expression, golden sunlight",
        43,
    ),
    (
        "3D Pixar style animation, a cute white duck waddles beside the dog in a red "
        "plaid shirt along a sunny Vietnamese alley, both looking at camera happily, "
        "pink bougainvillea flowers, warm golden light, ending shot",
        44,
    ),
]

all_frames = []
for prompt, seed in scenes:
    frames = pipe(
        prompt,
        negative_prompt=negative,
        num_frames=32,
        guidance_scale=7.5,
        num_inference_steps=25,
        generator=torch.Generator(device="cuda").manual_seed(seed),
    ).frames[0]
    all_frames.extend(frames)
    print("SCENE DONE seed", seed, flush=True)

export_to_video(all_frames, "phim_ai.mp4", fps=12)
print("DONE phim_ai.mp4")
