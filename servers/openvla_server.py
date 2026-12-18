import argparse

import json_numpy
import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import Response
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="openvla/openvla-7b-finetuned-libero-spatial")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--attn", default="sdpa", choices=["sdpa", "eager", "flash_attention_2"])
    args = parser.parse_args()

    device = pick_device()
    processor = AutoProcessor.from_pretrained(args.checkpoint, trust_remote_code=True)
    model = AutoModelForVision2Seq.from_pretrained(
        args.checkpoint,
        attn_implementation=args.attn,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).to(device)
    print(f"OpenVLA {args.checkpoint} trên {device}, norm_stats: {list(model.norm_stats)}")

    app = FastAPI()

    @app.post("/act")
    async def act(request: Request):
        data = json_numpy.loads(await request.body())
        prompt = f"In: What action should the robot take to {data['instruction'].lower()}?\nOut:"
        inputs = processor(prompt, Image.fromarray(data["image"]).convert("RGB")).to(device, dtype=torch.bfloat16)
        key = data.get("unnorm_key")
        if key not in model.norm_stats:
            key = next(iter(model.norm_stats))
        with torch.inference_mode():
            action = model.predict_action(**inputs, unnorm_key=key, do_sample=False)
        return Response(json_numpy.dumps(action), media_type="application/json")

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
