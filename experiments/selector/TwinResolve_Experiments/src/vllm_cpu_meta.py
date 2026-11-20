"""Warm only Qwen3's actual vLLM architecture metadata in one CPU process."""
from vllm.model_executor.models.registry import ModelRegistry,_fill_model_info_cache
model=ModelRegistry.models['Qwen3ForCausalLM']
_fill_model_info_cache([model])
assert model._load_modelinfo_from_cache(model._get_module_hash()) is not None
print('Verified CPU Qwen3 class metadata cache',flush=True)
