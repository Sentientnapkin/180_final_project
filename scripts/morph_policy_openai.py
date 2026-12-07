#!/usr/bin/env python3
"""Pass study decisions and blinded JPEG grids to a fixed Responses API model."""

import json
import os
import sys
from urllib.request import Request, urlopen

URL = "https://api.openai.com/v1/responses"


def main():
    request = json.load(sys.stdin)
    model = os.environ["MORPH_POLICY_MODEL"]
    key = os.environ["OPENAI_API_KEY"]
    payload = {
        "model": model,
        "instructions": request["system"],
        "input": [{
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": json.dumps({
                        name: value for name, value in request.items() if name not in ("system", "images")
                    }, separators=(",", ":")),
                },
                *(
                    {"type": "input_image", "image_url": image, "detail": "low"}
                    for image in request["images"]
                ),
            ],
        }],
        "text": {"format": {"type": "json_object"}},
        "max_output_tokens": 512,
        "store": False,
    }
    http = Request(URL, json.dumps(payload).encode(), {
        "Authorization": f"Bearer {key}", "Content-Type": "application/json",
    })
    with urlopen(http, timeout=90) as response:
        result = json.load(response)
    if result["status"] != "completed":
        raise RuntimeError("the policy did not return a complete decision")
    output = "".join(
        item["text"] for message in result["output"] if message["type"] == "message"
        for item in message["content"] if item["type"] == "output_text"
    )
    decision = json.loads(output)
    decision["usage"] = {
        "input_tokens": result["usage"]["input_tokens"],
        "output_tokens": result["usage"]["output_tokens"],
        "total_tokens": result["usage"]["total_tokens"],
        "model": result["model"],
    }
    print(json.dumps(decision, separators=(",", ":")))


if __name__ == "__main__":
    main()
