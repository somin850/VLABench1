import json
import os
import re
import torch

class BaseVLM():
    def __init__(self) -> None:
        self.name =self.get_name()

    def evaluate(self, input_dict, language, with_CoT=False):
        raise NotImplementedError
    
    def get_name(self):
        return "BaseVLM"


def _strip_json_comments(text):
    result = []
    in_string = False
    escaped = False
    i = 0

    while i < len(text):
        char = text[i]
        next_char = text[i + 1] if i + 1 < len(text) else ""

        if in_string:
            result.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            i += 1
            continue

        if char == '"':
            in_string = True
            result.append(char)
            i += 1
            continue

        if char == "/" and next_char == "/":
            i += 2
            while i < len(text) and text[i] not in "\r\n":
                i += 1
            continue

        if char == "#":
            i += 1
            while i < len(text) and text[i] not in "\r\n":
                i += 1
            continue

        result.append(char)
        i += 1

    return "".join(result)


def _remove_trailing_json_commas(text):
    return re.sub(r",\s*([}\]])", r"\1", text)


def _normalize_skill_sequence(parsed):
    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, dict):
        if "skill_sequence" in parsed and isinstance(parsed["skill_sequence"], list):
            return parsed["skill_sequence"]
        if "name" in parsed:
            return [parsed]
    raise ValueError("Unsupported skill sequence format")


def _json_candidate_variants(candidate):
    candidate = candidate.strip()
    variants = [candidate]

    cleaned = _remove_trailing_json_commas(_strip_json_comments(candidate)).strip()
    if cleaned and cleaned not in variants:
        variants.append(cleaned)

    for variant in list(variants):
        if variant.startswith("{"):
            wrapped = f"[{variant}]"
            if wrapped not in variants:
                variants.append(wrapped)

    return variants


def _load_skill_sequence_candidate(candidate):
    last_error = None
    for variant in _json_candidate_variants(candidate):
        try:
            return _normalize_skill_sequence(json.loads(variant))
        except Exception as exc:
            last_error = exc
    raise last_error or ValueError("No JSON candidate found")


def parse_skill_sequence_from_text(content):
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Empty model output")

    candidates = []
    json_blocks = re.findall(r"```json\s*(.*?)```", content, flags=re.IGNORECASE | re.DOTALL)
    candidates.extend(reversed(json_blocks))

    fenced_blocks = re.findall(r"```\s*(.*?)```", content, flags=re.DOTALL)
    for block in reversed(fenced_blocks):
        stripped = block.strip()
        if stripped.startswith(("[", "{")):
            candidates.append(stripped)

    stripped_content = content.strip()
    if stripped_content.startswith(("[", "{")):
        candidates.append(stripped_content)

    last_error = None
    for candidate in candidates:
        try:
            return _load_skill_sequence_candidate(candidate)
        except Exception as exc:
            last_error = exc

    raise last_error or ValueError("No parseable skill sequence found")
    
def get_ti_list(input_dict, language, with_CoT=False):
    if language == "zh":
        ti_list = []
        ti_list.append(["text", input_dict["pre_prompt"] ])
        if "shot_input_pic" in input_dict:
            for shot_num in input_dict["shot_input_pic"]:
                ti_list.append(["text", "示范"+shot_num+"输入图片:" ])
                ti_list.append(["image", input_dict["shot_input_pic"][shot_num]])
                ti_list.append(["text", "示范"+shot_num+"输入带编号标签的图片" ])
                ti_list.append(["image", input_dict["shot_input_pic_gt"][shot_num]])
                ti_list.append(["text", "示范"+shot_num+"语言指令:"])
                ti_list.append(["text", input_dict["shot_input_instruction"][shot_num]])
                ti_list.append(["text", "示范"+shot_num+"输出技能序列"])
                ti_list.append(["text", json.dumps(input_dict["shot_output"][shot_num])])
        ti_list.append(["text", "输入图片" ])
        ti_list.append(["image", input_dict["input_pic"]])
        ti_list.append(["text", "输入带编号标签的图片" ])
        ti_list.append(["image", input_dict["input_pic_gt"]])
        ti_list.append(["text", "语言指令:"])
        ti_list.append(["text", input_dict["input_instruction"]])
        ti_list.append(["text", "请你给出输出的技能序列"])
        if with_CoT:
            ti_list.append(["text", "请一步一步分析问题最后给出答案"])
    elif language == "en":
        ti_list = []
        ti_list.append(["text", input_dict["pre_prompt"] ])
        if "shot_input_pic" in input_dict:
            for shot_num in input_dict["shot_input_pic"]:
                ti_list.append(["text", "Example "+shot_num+" input picture:" ])
                ti_list.append(["image", input_dict["shot_input_pic"][shot_num]])
                ti_list.append(["text", "Example "+shot_num+" input picture with numbered tags" ])
                ti_list.append(["image", input_dict["shot_input_pic_gt"][shot_num]])
                ti_list.append(["text", "Example "+shot_num+" language instruction:"])
                ti_list.append(["text", input_dict["shot_input_instruction"][shot_num]])
                ti_list.append(["text", "Example "+shot_num+" output skill sequence"])
                ti_list.append(["text", json.dumps(input_dict["shot_output"][shot_num])])
        ti_list.append(["text", "Input picture" ])
        ti_list.append(["image", input_dict["input_pic"]])
        ti_list.append(["text", "Input picture with numbered tags" ])
        ti_list.append(["image", input_dict["input_pic_gt"]])
        ti_list.append(["text", "Language instruction:"])
        ti_list.append(["text", input_dict["input_instruction"]])
        ti_list.append(["text", "Please give the output skill sequence"])
        if with_CoT:
            ti_list.append(["text", "Please analyze the problem step by step and give the answer"])
    else:
        raise ValueError("language should be zh or en")
    return ti_list


PROMPT_LOG_KEYS = frozenset({"prompt_text", "chat_template_text"})


def serialize_ti_list_text(ti_list):
    """Serialize text/image turns for logging (images as paths)."""
    parts = []
    for kind, content in ti_list:
        if kind == "text":
            parts.append(content)
        elif kind == "image":
            parts.append(f"[IMAGE] {content}")
    return "\n\n".join(parts)


def format_prompt_txt(task_name, example_num, record):
    lines = [
        f"=== Task: {task_name} | Example: {example_num} ===",
        "",
        "=== Language instruction ===",
        record.get("input_instruction", ""),
        "",
        "=== Image paths ===",
    ]
    for path in record.get("image_paths", []):
        lines.append(f"- {path}")
    if record.get("few_shot"):
        lines.extend(["", "=== Few-shot examples ===", json.dumps(record["few_shot"], indent=2, ensure_ascii=False)])
    if record.get("chat_template_text"):
        lines.extend(["", "=== Chat template text (model input) ===", record["chat_template_text"]])
    lines.extend(["", "=== Full prompt turns (text + image paths) ===", record.get("ti_list_text", "")])
    return "\n".join(lines) + "\n"
