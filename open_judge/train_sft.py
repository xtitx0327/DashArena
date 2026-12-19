from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig
from qwen_vl_utils import process_vision_info
from torch.utils.data import Dataset
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from trl import SFTConfig, SFTTrainer


def read_jsonl(path: Path) -> list[dict[str, Any]]:
	return [json.loads(line) for line in path.read_text(encoding = 'utf-8').splitlines() if line.strip()]


class JsonListDataset(Dataset):
	def __init__(self, rows: list[dict[str, Any]]):
		self.rows = rows

	def __len__(self) -> int:
		return len(self.rows)

	def __getitem__(self, index: int) -> dict[str, Any]:
		return self.rows[index]


def resolve_messages(messages: list[dict[str, Any]], data_dir: Path, min_pixels: int | None = None, max_pixels: int | None = None) -> list[dict[str, Any]]:
	resolved: list[dict[str, Any]] = []
	for message in messages:
		content = message.get('content')
		if not isinstance(content, list):
			resolved.append(message)
			continue
		parts: list[dict[str, Any]] = []
		for part in content:
			if part.get('type') == 'image' and isinstance(part.get('image'), str):
				image = part['image']
				if not image.startswith(('http://', 'https://', 'data:', 'file://')):
					image = (data_dir / image).resolve().as_uri()
				item = {**part, 'image': image}
				if min_pixels is not None:
					item['min_pixels'] = min_pixels
				if max_pixels is not None:
					item['max_pixels'] = max_pixels
				parts.append(item)
			else:
				parts.append(part)
		resolved.append({'role': message['role'], 'content': parts})
	return resolved


def vision_info(messages: list[dict[str, Any]]) -> tuple[Any, Any, dict[str, Any]]:
	try:
		images, videos, video_kwargs = process_vision_info(
			messages,
			image_patch_size = 16,
			return_video_kwargs = True,
			return_video_metadata = True
		)
		return images, videos, video_kwargs
	except TypeError:
		images, videos = process_vision_info(messages)
		return images, videos, {}


class Qwen3VLCollator:
	def __init__(self, processor: Any, data_dir: Path, min_pixels: int | None, max_pixels: int | None):
		self.processor = processor
		self.data_dir = data_dir
		self.min_pixels = min_pixels
		self.max_pixels = max_pixels
		self.pad_id = processor.tokenizer.pad_token_id
		self.ignore_ids = {
			token_id for token_id in (
				processor.tokenizer.convert_tokens_to_ids(token)
				for token in ['<|vision_start|>', '<|vision_end|>', '<|image_pad|>', '<|video_pad|>']
			)
			if isinstance(token_id, int) and token_id >= 0
		}

	def __call__(self, examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
		messages = [resolve_messages(example['messages'], self.data_dir, self.min_pixels, self.max_pixels) for example in examples]
		prompts = [message[:-1] for message in messages]
		full_texts = [self.processor.apply_chat_template(message, tokenize = False, add_generation_prompt = False) for message in messages]
		prompt_texts = [self.processor.apply_chat_template(message, tokenize = False, add_generation_prompt = True) for message in prompts]
		image_inputs = []
		video_inputs = []
		for message in messages:
			images, videos, _ = vision_info(message)
			image_inputs.append(images)
			video_inputs.append(videos)
		vision_kwargs: dict[str, Any] = {'images': image_inputs}
		if any(video_inputs):
			vision_kwargs['videos'] = video_inputs
		batch = self.processor(text = full_texts, padding = True, return_tensors = 'pt', **vision_kwargs)
		prompt_batch = self.processor(text = prompt_texts, padding = True, return_tensors = 'pt', **vision_kwargs)
		labels = batch['input_ids'].clone()
		for index, prompt_ids in enumerate(prompt_batch['input_ids']):
			prompt_len = int((prompt_ids != self.pad_id).sum().item())
			labels[index, :prompt_len] = -100
		labels[labels == self.pad_id] = -100
		for token_id in self.ignore_ids:
			labels[labels == token_id] = -100
		batch['labels'] = labels
		return batch


def trainer_kwargs(trainer: Any, processor: Any) -> dict[str, Any]:
	params = inspect.signature(trainer.__init__).parameters
	if 'processing_class' in params:
		return {'processing_class': processor}
	return {'tokenizer': processor.tokenizer}


def text_chars(row: dict[str, Any]) -> int:
	total = 0
	for message in row.get('messages', []):
		content = message.get('content')
		if isinstance(content, str):
			total += len(content)
		elif isinstance(content, list):
			total += sum(len(part.get('text', '')) for part in content)
	return total


def filter_rows(rows: list[dict[str, Any]], max_text_chars: int) -> list[dict[str, Any]]:
	if max_text_chars <= 0:
		return rows
	return [row for row in rows if text_chars(row) <= max_text_chars]


def image_count(row: dict[str, Any]) -> int:
	total = 0
	for message in row.get('messages', []):
		content = message.get('content')
		if isinstance(content, list):
			total += sum(1 for part in content if part.get('type') == 'image')
	return total


def print_dataset_stats(name: str, rows: list[dict[str, Any]]) -> None:
	if not rows:
		print(f'{name}: 0 samples')
		return
	chars = [text_chars(row) for row in rows]
	images = [image_count(row) for row in rows]
	print(f'{name}: {len(rows)} samples, max_text_chars={max(chars)}, avg_text_chars={sum(chars) / len(chars):.1f}, max_images={max(images)}, avg_images={sum(images) / len(images):.2f}')


def main() -> None:
	parser = argparse.ArgumentParser()
	parser.add_argument('--data-dir', required = True)
	parser.add_argument('--train-file', default = 'train.jsonl')
	parser.add_argument('--output-dir', required = True)
	parser.add_argument('--model-name', default = 'Qwen/Qwen3-VL-8B-Instruct')
	parser.add_argument('--epochs', type = float, default = 2.0)
	parser.add_argument('--batch-size', type = int, default = 1)
	parser.add_argument('--grad-accum', type = int, default = 8)
	parser.add_argument('--lr', type = float, default = 1e-4)
	parser.add_argument('--lora-r', type = int, default = 16)
	parser.add_argument('--lora-alpha', type = int, default = 32)
	parser.add_argument('--min-pixels', type = int, default = 200704)
	parser.add_argument('--max-pixels', type = int, default = 401408)
	parser.add_argument('--attn-implementation', default = 'sdpa')
	parser.add_argument('--max-text-chars', type = int, default = 0)
	parser.add_argument('--logging-steps', type = int, default = 1)
	parser.add_argument('--save-steps', type = int, default = 50)
	args = parser.parse_args()

	data_dir = Path(args.data_dir).resolve()
	train_rows = filter_rows(read_jsonl(data_dir / args.train_file), args.max_text_chars)
	print_dataset_stats('train', train_rows)
	train_dataset = JsonListDataset(train_rows)

	processor = AutoProcessor.from_pretrained(args.model_name, min_pixels = args.min_pixels, max_pixels = args.max_pixels, trust_remote_code = True)
	processor.tokenizer.padding_side = 'right'
	model = Qwen3VLForConditionalGeneration.from_pretrained(
		args.model_name,
		torch_dtype = torch.bfloat16,
		device_map = 'auto',
		attn_implementation = args.attn_implementation,
		trust_remote_code = True
	)
	model.config.use_cache = False
	model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {'use_reentrant': False})

	peft_config = LoraConfig(
		r = args.lora_r,
		lora_alpha = args.lora_alpha,
		lora_dropout = 0.05,
		bias = 'none',
		task_type = 'CAUSAL_LM',
		target_modules = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
	)
	config = SFTConfig(
		output_dir = args.output_dir,
		num_train_epochs = args.epochs,
		per_device_train_batch_size = args.batch_size,
		per_device_eval_batch_size = 1,
		gradient_accumulation_steps = args.grad_accum,
		gradient_checkpointing = True,
		gradient_checkpointing_kwargs = {'use_reentrant': False},
		learning_rate = args.lr,
		warmup_ratio = 0.03,
		lr_scheduler_type = 'cosine',
		optim = 'adamw_torch_fused',
		bf16 = True,
		tf32 = True,
		logging_steps = args.logging_steps,
		save_steps = args.save_steps,
		save_total_limit = 3,
		eval_strategy = 'no',
		max_length = None,
		report_to = ['tensorboard'],
		remove_unused_columns = False,
		dataset_kwargs = {'skip_prepare_dataset': True},
		dataset_text_field = 'messages'
	)
	collator = Qwen3VLCollator(processor, data_dir, args.min_pixels, args.max_pixels)
	trainer = SFTTrainer(
		model = model,
		args = config,
		train_dataset = train_dataset,
		data_collator = collator,
		peft_config = peft_config,
		**trainer_kwargs(SFTTrainer, processor)
	)
	trainer.train()
	trainer.save_model(args.output_dir)
	processor.save_pretrained(args.output_dir)


if __name__ == '__main__':
	main()
