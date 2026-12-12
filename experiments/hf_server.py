"""A minimal OpenAI-compatible server around a Hugging Face VLM, for a laptop without vLLM.

It produced the reference runs in the README. It serves one request at a time and is not for
production: on a GPU server, use vLLM (``vllm serve <model>``) and point vieval at it instead.

    uv run --with torch --with "transformers>=4.57" --with pillow --with accelerate \\
        python experiments/hf_server.py --model Qwen/Qwen3-VL-2B-Instruct --port 8009

Closed questions: when a request carries ``structured_outputs.choice`` (or ``guided_choice``), the
answer is the allowed string with the highest log-likelihood after the prompt, the same set of
answers vLLM's choice constraint allows (vLLM picks greedily token by token; for one-token options
such as letters the two agree).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

LOCK = threading.Lock()
STATE: dict = {}


def to_hf_messages(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, str):
            out.append({"role": m["role"], "content": [{"type": "text", "text": content}]})
            continue
        parts = []
        for p in content or []:
            if p.get("type") == "image_url":
                url = p["image_url"]["url"]
                if not url.startswith("data:"):
                    raise ValueError("this server takes base64 data URLs only (vieval's default)")
                raw = base64.b64decode(url.split(",", 1)[1])
                parts.append({"type": "image", "image": Image.open(io.BytesIO(raw)).convert("RGB")})
            elif p.get("type") == "text":
                parts.append({"type": "text", "text": p["text"]})
            else:
                raise ValueError(f"unsupported content part {p.get('type')!r}")
        out.append({"role": m["role"], "content": parts})
    return out


@torch.inference_mode()
def answer(body: dict) -> tuple[str, int, int]:
    processor, model, device = STATE["processor"], STATE["model"], STATE["device"]
    template_kwargs = body.get("chat_template_kwargs") or {}  # e.g. enable_thinking=False
    inputs = processor.apply_chat_template(
        to_hf_messages(body["messages"]),
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        **template_kwargs,
    ).to(device)
    n_prompt = int(inputs["input_ids"].shape[1])
    choices = (body.get("structured_outputs") or {}).get("choice") or body.get("guided_choice")
    if choices:
        best, best_lp = choices[0], -float("inf")
        last = torch.log_softmax(model(**inputs).logits[:, -1, :].float(), -1)
        for c in choices:
            ids = processor.tokenizer(c, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
            if ids.shape[1] == 1:
                lp = last[0, ids[0, 0]].item()
            else:  # a multi-token option: teacher-force it and sum its log-probs
                full = {}
                for key, value in inputs.items():  # every per-token tensor grows with the option
                    if torch.is_tensor(value) and value.dim() == 2 and value.shape[1] == n_prompt:
                        pad = (
                            ids
                            if key == "input_ids"
                            else (torch.ones_like(ids) if key == "attention_mask" else torch.zeros_like(ids))
                        )
                        full[key] = torch.cat([value, pad.to(value.dtype)], 1)
                    else:
                        full[key] = value
                logits = model(**full).logits[:, n_prompt - 1 : -1, :]
                lp = torch.log_softmax(logits.float(), -1).gather(-1, ids.unsqueeze(-1)).sum().item()
            if lp > best_lp:
                best, best_lp = c, lp
        return best, n_prompt, 1
    max_new = int(body.get("max_tokens") or 64)
    out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
    new = out[0, n_prompt:]
    return processor.decode(new, skip_special_tokens=True).strip(), n_prompt, int(new.shape[0])


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code: int, obj: dict):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(200, {"object": "list", "data": [{"id": STATE["model_id"], "object": "model"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        try:
            with LOCK:
                t0 = time.time()
                text, n_prompt, n_out = answer(body)
            limit = int(body.get("max_tokens") or 64)
            self._send(
                200,
                {
                    "object": "chat.completion",
                    "model": STATE["model_id"],
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": "length" if n_out >= limit else "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": n_prompt, "completion_tokens": n_out},
                    "server_seconds": round(time.time() - t0, 3),
                },
            )
        except Exception as e:  # the client records it per item
            self._send(500, {"error": {"message": f"{type(e).__name__}: {e}"}})


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--port", type=int, default=8009)
    p.add_argument("--max-pixels", type=int, default=768 * 28 * 28, help="caps image tokens (Qwen-VL processors)")
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.bfloat16 if device != "cpu" else torch.float32
    kwargs = {"max_pixels": args.max_pixels} if args.max_pixels else {}
    STATE.update(
        model_id=args.model,
        device=device,
        processor=AutoProcessor.from_pretrained(args.model, **kwargs),
        model=AutoModelForImageTextToText.from_pretrained(args.model, dtype=dtype).to(device).eval(),
    )
    print(f"{args.model} on {device} at http://127.0.0.1:{args.port}/v1", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
