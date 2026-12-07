#!/usr/bin/env python3
"""Run a fixed local Qwen2.5-VL policy for both study arms and the tournament."""

import json
import re
import sys

MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
JPEG_PREFIX = "data:image/jpeg;base64,"
MAX_NEW_TOKENS = 192


def messages_for(request):
    metadata = {key: value for key, value in request.items() if key not in ("system", "images")}
    content = [{"type": "text", "text": json.dumps(metadata, separators=(",", ":"))}]
    for image in request["images"]:
        if not isinstance(image, str) or not image.startswith(JPEG_PREFIX):
            raise ValueError("the model accepts only inline JPEG grids")
        content.append({"type": "image", "image": image})
    return [
        {"role": "system", "content": [{"type": "text", "text": request["system"]}]},
        {"role": "user", "content": content},
    ]


def parse_decision(generated):
    text = generated.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.IGNORECASE | re.DOTALL)
    decision = json.loads(fence.group(1) if fence else text)
    if not isinstance(decision, dict):
        raise ValueError("the model decision must be one JSON object")
    return decision


def infer(request):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from transformers.utils import logging

    logging.set_verbosity_error()
    logging.disable_progress_bar()
    if not torch.cuda.is_available():
        raise RuntimeError("the local policy requires a visible CUDA device")
    device = torch.device("cuda", 0)
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL,
        revision=REVISION,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": device},
    ).eval()
    inputs = processor.apply_chat_template(
        messages_for(request),
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(device)
    input_tokens = inputs["input_ids"].shape[-1]
    with torch.inference_mode():
        output = model.generate(**inputs, do_sample=False, max_new_tokens=MAX_NEW_TOKENS)
    new_tokens = output[:, input_tokens:]
    output_tokens = new_tokens.shape[-1]
    decision = parse_decision(processor.batch_decode(new_tokens, skip_special_tokens=True)[0])
    decision["usage"] = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "model": f"{MODEL}@{REVISION}",
    }
    return decision


def main():
    request = json.load(sys.stdin)
    decision = infer(request)
    print(json.dumps(decision, separators=(",", ":")))


if __name__ == "__main__":
    main()
