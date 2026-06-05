from VLABench.evaluation.model.vlm.base import *


class GPT_4v(BaseVLM):
    def __init__(self, api_key=None, base_url=None) -> None:
        self.api_key = api_key
        self.base_url = base_url
        super().__init__()

    def evaluate(self, input_dict, language, with_CoT=False):
        from VLABench.utils.gpt_utils import build_prompt_with_tilist, query_gpt4_v
        ti_list = []
        ti_list.append(["text", input_dict["pre_prompt"] ])

        ti_list = get_ti_list(input_dict, language, with_CoT)

        prompt = build_prompt_with_tilist(ti_list)
        output = {}
        try:
            content = query_gpt4_v(prompt, api_key=self.api_key, base_url=self.base_url)
        except Exception as e:
            output["origin_output"] = str(e)
            output["format_error"] = "format_error"
            return output
        output["origin_output"] = content
        try:
            output["skill_sequence"] = parse_skill_sequence_from_text(content)
        except:
            output["format_error"] = "format_error"
        return output

    def get_name(self):
        return "GPT_4v"
