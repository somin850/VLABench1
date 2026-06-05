'''
Pass the local image base64 code to the OpenAI API to get the image captioning result.
'''
from openai import OpenAI
import os
import base64
import json
import time

def convert_base64_to_data_uri(base64_image):
    def _get_mime_type_from_data_uri(base64_image):
        # Decode the base64 string
        image_data = base64.b64decode(base64_image)
        # Check the first few bytes for known signatures
        if image_data.startswith(b"\xff\xd8\xff"):
            return "image/jpeg"
        elif image_data.startswith(b"\x89PNG\r\n\x1a\n"):
            return "image/png"
        elif image_data.startswith(b"GIF87a") or image_data.startswith(b"GIF89a"):
            return "image/gif"
        elif image_data.startswith(b"RIFF") and image_data[8:12] == b"WEBP":
            return "image/webp"
        return "image/jpeg"  # use jpeg for unknown formats, best guess.

    mime_type = _get_mime_type_from_data_uri(base64_image)
    data_uri = f"data:{mime_type};base64,{base64_image}"
    return data_uri

def encode_image(image_path):
  with open(image_path, "rb") as image_file:
    return base64.b64encode(image_file.read()).decode('utf-8')


def resolve_gpt_model(model=None, base_url=None):
    if model:
        return model
    for env_key in ("VLABENCH_GPT_MODEL", "OPENROUTER_MODEL", "OPENAI_MODEL"):
        env_model = os.environ.get(env_key)
        if env_model:
            return env_model
    if "openrouter" in (base_url or os.environ.get("OPENAI_BASE_URL", "")).lower():
        return "openai/gpt-4o"
    return "gpt-4o"


def query_gpt4_v(prompt, history=[], model=None, **kwargs):
    api_key = kwargs.get("api_key") or os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
    base_url = kwargs.get("base_url") or os.environ.get("OPENAI_BASE_URL") or os.environ.get("OPENROUTER_BASE_URL")
    model = resolve_gpt_model(model, base_url)

    default_headers = {}
    if "openrouter" in (base_url or "").lower():
        default_headers = {
            "HTTP-Referer": os.environ.get("OPENROUTER_HTTP_REFERER", "https://github.com/OpenMOSS/VLABench"),
            "X-Title": os.environ.get("OPENROUTER_APP_TITLE", "VLABench"),
        }

    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
        default_headers=default_headers or None,
    )

    max_retries = 5
    for attempt in range(max_retries):
        try:
            messages = []
            for q, a in history:
                messages.append({"role": "user", "content": q})
                messages.append({"role": "assistant", "content": a})
            messages.append({"role": "user", "content": prompt})
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=4096,
            )
        except Exception as e:
            print(f"openai error, model={model}, base_url={base_url}, attempt={attempt + 1}/{max_retries}, {e}")
            if attempt + 1 >= max_retries:
                raise
            time.sleep(min(2 ** attempt, 30))
            continue

        choices = getattr(response, "choices", None)
        if not choices:
            rid = getattr(response, "id", None)
            print(
                f"openai empty choices, model={model}, id={rid}, "
                f"attempt={attempt + 1}/{max_retries}"
            )
            if attempt + 1 >= max_retries:
                raise RuntimeError(
                    f"API returned no choices after {max_retries} attempts "
                    f"(model={model}, response_id={rid})"
                )
            time.sleep(min(2 ** attempt, 30))
            continue

        message = choices[0].message
        content = message.content if message else None
        if not content:
            print(
                f"openai empty message content, model={model}, "
                f"attempt={attempt + 1}/{max_retries}"
            )
            if attempt + 1 >= max_retries:
                raise RuntimeError(
                    f"API returned empty content after {max_retries} attempts (model={model})"
                )
            time.sleep(min(2 ** attempt, 30))
            continue
        return content

def build_prompts(text, image_paths):
    prompt = list()
    for image_path in image_paths:
        base64image = encode_image(image_path)
        uri = convert_base64_to_data_uri(base64image)
        prompt.append({"type": "image_url", "image_url": {"url": uri}})
    prompt.append({"type": "text", "text": text})
    return prompt

def build_prompt_with_tilist(text_image_list):
    prompt = list()
    for ti_context in text_image_list:
        if ti_context[0] == 'text':
            text = ti_context[1]
            prompt.append({"type": "text", "text": text})
        elif ti_context[0] == 'image':
            image_path = ti_context[1]
            base64image = encode_image(image_path)
            uri = convert_base64_to_data_uri(base64image)
            prompt.append({"type": "image_url", "image_url": {"url": uri}})
    return prompt