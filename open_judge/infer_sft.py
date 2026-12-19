from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from open_judge.train_sft import read_jsonl, resolve_messages, vision_info


def generate_one(model: Any, processor: Any, messages: list[dict[str, Any]], max_new_tokens: int) -> str:
	prompt = messages[:-1]
	text = processor.apply_chat_template(prompt, tokenize = False, add_generation_prompt = True)
	images, videos, _ = vision_info(prompt)
	vision_kwargs: dict[str, Any] = {'images': [images]}
	if videos:
		vision_kwargs['videos'] = [videos]
	inputs = processor(text = [text], padding = True, return_tensors = 'pt', **vision_kwargs).to(model.device)
	with torch.no_grad():
		output_ids = model.generate(**inputs, max_new_tokens = max_new_tokens, do_sample = False)
	generated = output_ids[:, inputs['input_ids'].shape[-1]:]
	return processor.batch_decode(generated, skip_special_tokens = True, clean_up_tokenization_spaces = False)[0]


def main() -> None:
	parser = argparse.ArgumentParser()
	parser.add_argument('--data-dir', required = True)
	parser.add_argument('--split', default = 'test')
	parser.add_argument('--out-file', required = True)
	parser.add_argument('--model-name', default = 'Qwen/Qwen3-VL-8B-Instruct')
	parser.add_argument('--adapter-dir', default = '')
	parser.add_argument('--max-new-tokens', type = int, default = 1536)
	parser.add_argument('--min-pixels', type = int, default = 200704)
	parser.add_argument('--max-pixels', type = int, default = 401408)
	parser.add_argument('--attn-implementation', default = 'sdpa')
	args = parser.parse_args()

	data_dir = Path(args.data_dir).resolve()
	rows = read_jsonl(data_dir / f'{args.split}.jsonl')
	processor = AutoProcessor.from_pretrained(args.adapter_dir or args.model_name, min_pixels = args.min_pixels, max_pixels = args.max_pixels, trust_remote_code = True)
	processor.tokenizer.padding_side = 'right'
	model = Qwen3VLForConditionalGeneration.from_pretrained(
		args.model_name,
		torch_dtype = torch.bfloat16,
		device_map = 'auto',
		attn_implementation = args.attn_implementation,
		trust_remote_code = True
	)
	if args.adapter_dir:
		model = PeftModel.from_pretrained(model, args.adapter_dir)
	model.eval()

	out_path = Path(args.out_file)
	out_path.parent.mkdir(parents = True, exist_ok = True)
	with out_path.open('w', encoding = 'utf-8') as file:
		for row in rows:
			messages = resolve_messages(row['messages'], data_dir, args.min_pixels, args.max_pixels)
			output = generate_one(model, processor, messages, args.max_new_tokens)
			file.write(json.dumps({'id': row['id'], 'label': row['label'], 'prediction': output}, ensure_ascii = False) + '\n')
			file.flush()


if __name__ == '__main__':
	main()
