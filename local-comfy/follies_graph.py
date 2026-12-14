#!/usr/bin/env python3
"""The shared Follies render graph: Qwen-Image-Edit Q4 + Lightning + the f0llie5 style LoRA.

Other scripts import this module, set OUT to their own folder, and call run().
"""
import json, os, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import smoke_test as S
from build_workflows import NEGATIVE, STEPS
from expression_run import upload

LORA, STRENGTH = "follies-final.safetensors", 1.2
OUT = "/home/wilson/scratch/follies-graph"

def run(name, prompt, image1=None, seed=7, w=1024, h=1024):
    dest = f"{OUT}/{name}.png"
    if os.path.exists(dest):
        print(name, "cached"); return dest
    g = {
     "2": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "qwen-image-edit-2511-Q4_K_S.gguf"}},
     "3": {"class_type": "LoraLoaderModelOnly", "inputs": {"lora_name": "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors", "strength_model": 1.0, "model": ["2", 0]}},
     "30": {"class_type": "LoraLoaderModelOnly", "inputs": {"lora_name": LORA, "strength_model": STRENGTH, "model": ["3", 0]}},
     "4": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_2.5_vl_7b_fp8_scaled.safetensors", "type": "qwen_image", "device": "default"}},
     "5": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
     "11": {"class_type": "EmptySD3LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
     "21": {"class_type": "TextEncodeQwenImageEditPlus", "inputs": {"prompt": NEGATIVE, "clip": ["4", 0]}},
     "23": {"class_type": "VAEDecode", "inputs": {"samples": ["22", 0], "vae": ["5", 0]}},
    }
    enc = {"prompt": prompt, "clip": ["4", 0], "vae": ["5", 0]}
    if image1:
        g["6"] = {"class_type": "LoadImage", "inputs": {"image": upload(image1)}}
        enc["image1"] = ["6", 0]
    g["20"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": enc}
    g["22"] = {"class_type": "KSampler", "inputs": {"seed": seed, "steps": STEPS, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0, "model": ["30", 0], "positive": ["20", 0], "negative": ["21", 0], "latent_image": ["11", 0]}}
    g["99"] = {"class_type": "SaveImage", "inputs": {"filename_prefix": f"follies/{name}", "images": ["23", 0]}}
    r = S.api("/prompt", {"prompt": g, "client_id": "follies"})
    if "prompt_id" not in r:
        print(name, "REJECTED", json.dumps(r)[:400]); return None
    pid = r["prompt_id"]
    while True:
        hist = S.api(f"/history/{pid}")
        if pid in hist: break
        time.sleep(4)
    if hist[pid]["status"].get("status_str") != "success":
        print(name, "FAILED"); return None
    o = hist[pid]["outputs"]["99"]["images"][0]
    with urllib.request.urlopen(S.HOST + f"/view?filename={o['filename']}&subfolder={o.get('subfolder','')}&type=output", timeout=300) as rr:
        open(dest, "wb").write(rr.read())
    print(name, "->", dest)
    return dest
