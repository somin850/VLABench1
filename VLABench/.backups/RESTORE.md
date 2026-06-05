# VLABench smoke-test backup (2026-06-03)

Restore originals:

```bash
cd /home2/isomin/VLABench/VLABench
cp .backups/qwen_vl.py.bak VLABench/evaluation/model/vlm/qwen_vl.py
cp .backups/evaluate_vlm.py.bak scripts/evaluate_vlm.py
cp .backups/vlm.py.bak VLABench/evaluation/evaluator/vlm.py
```

## What changed for smoke test

| File | Change |
|------|--------|
| `qwen_vl.py` | `max_new_tokens`: 128 → 512 |
| `evaluate_vlm.py` | add `--max-examples` |
| `vlm.py` | `evaluate(..., max_examples=None)` + slice test list |

Note: `vlm.py.bak` already includes the earlier `eval_dim` fix in `get_final_score_dict`.

## gpt4.py parser backup (2026-06-04)

Restore original parser:

```bash
cp .backups/gpt4.py.bak-parser VLABench/evaluation/model/vlm/gpt4.py
```

Original parser:

```python
json_data = content.split("```json")[1].split("```")[0]
output["skill_sequence"] = json.loads(json_data)
```
