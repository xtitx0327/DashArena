from __future__ import annotations

import base64
import io
import json
import re
from pathlib import Path
from typing import Any

from PIL import Image


MAX_IMAGE_SIDE = 2048


def read_json(path: Path) -> Any:
	return json.loads(path.read_text(encoding = 'utf-8-sig'))


def write_json(path: Path, data: Any) -> None:
	path.parent.mkdir(parents = True, exist_ok = True)
	path.write_text(json.dumps(data, ensure_ascii = False, indent = 2), encoding = 'utf-8')


def image_bytes(path: Path) -> bytes:
	with Image.open(path) as image:
		width, height = image.size
		if max(width, height) <= MAX_IMAGE_SIDE:
			return path.read_bytes()
		image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
		buffer = io.BytesIO()
		image.save(buffer, format = 'PNG')
		return buffer.getvalue()


def image_part(path: Path) -> dict[str, Any]:
	data = base64.b64encode(image_bytes(path)).decode('utf-8')
	return {'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{data}'}}


def image_data_url(path: Path) -> str:
	data = base64.b64encode(image_bytes(path)).decode('utf-8')
	return f'data:image/png;base64,{data}'


def extract_json(text: str) -> dict[str, Any]:
	match = re.search(r'```(?:json)?\s*(.*?)```', text, re.DOTALL | re.IGNORECASE)
	if match:
		text = match.group(1)
	else:
		match = re.search(r'({.*})', text, re.DOTALL)
		if match:
			text = match.group(1)
	return json.loads(text)


def extract_html(text: str) -> str:
	match = re.search(r'```(?:html)?\s*(.*?)```', text, re.DOTALL | re.IGNORECASE)
	html = match.group(1) if match else text
	start = html.lower().find('<!doctype')
	if start < 0:
		start = html.lower().find('<html')
	return html[start:].strip() if start >= 0 else html.strip()


def html_is_complete(html: str) -> bool:
	text = html.strip()
	lower = text.lower()
	if not text or '<html' not in lower or '</html>' not in lower or '</body>' not in lower:
		return False
	return lower.count('<script') == lower.count('</script>')


def data_test_ids(html: str) -> list[str]:
	items = re.findall(r'data-test-id\s*=\s*["\']([^"\']+)["\']', html)
	return sorted({item for item in items if '${' not in item and '}' not in item})
