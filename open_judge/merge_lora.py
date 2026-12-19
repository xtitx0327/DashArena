from __future__ import annotations

import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


def main() -> None:
	if len(sys.argv) != 4:
		raise SystemExit('usage: python -m open_judge.merge_lora BASE_MODEL ADAPTER_DIR OUTPUT_DIR')
	base_model, adapter_dir, output_dir = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
	model = Qwen3VLForConditionalGeneration.from_pretrained(
		base_model,
		torch_dtype = torch.bfloat16,
		device_map = 'auto',
		low_cpu_mem_usage = True,
		trust_remote_code = True
	)
	merged = PeftModel.from_pretrained(model, adapter_dir).merge_and_unload(safe_merge = True)
	output_dir.mkdir(parents = True, exist_ok = True)
	merged.save_pretrained(output_dir, safe_serialization = True, max_shard_size = '5GB')
	AutoProcessor.from_pretrained(adapter_dir, trust_remote_code = True).save_pretrained(output_dir)


if __name__ == '__main__':
	main()
