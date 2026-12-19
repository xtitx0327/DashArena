from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from PIL import Image, ImageStat
from playwright.sync_api import Page, sync_playwright

from dasharena.io_utils import read_json, write_json
from dasharena.trajectory_schema import validate_trajectory


WAIT_MS = 900
INITIAL_WAIT_MS = 5000
SCREENSHOT_TIMEOUT_MS = 10000
VENDOR_DIR = Path(__file__).resolve().parent / 'vendor'
URL_NORMALIZATION_SCRIPT = r'''(() => {
	const records = [];
	const normalize = value => {
		const text = String(value);
		const marker = '/data/';
		const index = text.indexOf(marker);
		if (index < 0) return text;
		const tail = text.slice(index + marker.length);
		const queryIndex = tail.indexOf('?');
		let filename = queryIndex < 0 ? tail : tail.slice(0, queryIndex);
		const query = queryIndex < 0 ? '' : tail.slice(queryIndex);
		for (let attempt = 0; attempt < 3; attempt++) {
			try {
				const decoded = decodeURIComponent(filename);
				if (decoded === filename) break;
				filename = decoded;
			} catch (error) {
				break;
			}
		}
		const normalized = text.slice(0, index + marker.length) + filename.split('/').map(encodeURIComponent).join('/') + query;
		if (normalized === text) return text;
		records.push({original: text, normalized});
		return normalized;
	};
	Object.defineProperty(window, '__dasharenaUrlNormalizations', {value: records});
	if (window.fetch) {
		const nativeFetch = window.fetch.bind(window);
		window.fetch = (input, init) => {
			if (typeof input === 'string' || input instanceof URL) return nativeFetch(normalize(input), init);
			if (input instanceof Request) return nativeFetch(new Request(normalize(input.url), input), init);
			return nativeFetch(input, init);
		};
	}
	const nativeOpen = XMLHttpRequest.prototype.open;
	XMLHttpRequest.prototype.open = function(method, url, ...rest) {
		return nativeOpen.call(this, method, normalize(url), ...rest);
	};
})();'''


def normalize_target(target: str) -> str:
	text = target.strip()
	match = re.fullmatch(r'\[data-test-id=(["\'])(.+?)\1\]', text)
	if match:
		return match.group(2)
	return text


def selector(target: str) -> str:
	target = normalize_target(target)
	return f'[data-test-id="{target}"]'


def vendor_resource(url: str) -> tuple[Path, str] | None:
	value = url.lower()
	if 'dist/echarts.min.js' in value or ('echarts@5/' in value and value.endswith('/echarts.min.js')):
		return VENDOR_DIR / 'echarts.min.js', 'application/javascript'
	if 'papaparse.min.js' in value or value.endswith('/papa.min.js'):
		return VENDOR_DIR / 'papaparse.min.js', 'application/javascript'
	if value.startswith('https://cdn.tailwindcss.com'):
		return VENDOR_DIR / 'tailwind-browser.js', 'application/javascript'
	if 'us-atlas@3/states-10m.json' in value:
		return VENDOR_DIR / 'us-states-10m.json', 'application/json'
	return None


def data_resource(url: str, data_dir: Path | None) -> Path | None:
	if data_dir is None:
		return None
	path = urlparse(url).path
	if '/data/' not in path:
		return None
	filename = path.split('/data/', 1)[1]
	for _ in range(3):
		decoded = unquote(filename)
		if decoded == filename:
			break
		filename = decoded
	if not filename or Path(filename).name != filename:
		return None
	target = data_dir.resolve() / filename
	return target if target.is_file() and target.parent == data_dir.resolve() else None


def page_signature(page: Page) -> dict[str, Any]:
	return page.evaluate('''() => {
		const hashText = text => {
			let hash = 2166136261;
			for (let i = 0; i < text.length; i++) {
				hash ^= text.charCodeAt(i);
				hash = Math.imul(hash, 16777619);
			}
			return (hash >>> 0).toString(16);
		};
		const chartData = el => {
			try {
				const instance = window.echarts && window.echarts.getInstanceByDom(el);
				if (!instance) return [];
				return instance.getModel().getSeries().map(series => {
					const data = series.getData();
					const dimensions = data.dimensions || [];
					const rows = [];
					for (let index = 0; index < data.count(); index++) {
						rows.push(dimensions.map(dimension => data.get(dimension, index)));
					}
					return {
						type: series.subType || '',
						name: series.name || '',
						count: data.count(),
						dimensions,
						hash: hashText(JSON.stringify(rows)),
						sample: rows.slice(0, 20)
					};
				});
			} catch (error) {
				return [];
			}
		};
		const isChartLike = el => {
			const id = el.getAttribute('data-test-id') || '';
			const className = String(el.className || '').toLowerCase();
			return id.startsWith('chart-') || id.includes('-chart') || className.includes('chart') || !!el.querySelector('canvas, svg');
		};
		const charts = [];
		for (const el of document.querySelectorAll('[data-test-id]')) {
			if (!isChartLike(el)) continue;
			const rect = el.getBoundingClientRect();
			charts.push({
				id: el.getAttribute('data-test-id'),
				text: (el.innerText || '').slice(0, 500),
				eventHandlers: (() => {
					try {
						const instance = window.echarts && window.echarts.getInstanceByDom(el);
						return instance ? Object.keys(instance._$handlers || {}) : [];
					} catch (error) {
						return [];
					}
				})(),
				className: el.className || '',
				rect: {width: Math.round(rect.width), height: Math.round(rect.height), display: getComputedStyle(el).display, visibility: getComputedStyle(el).visibility},
				canvas: Array.from(el.querySelectorAll('canvas')).map(canvas => ({width: canvas.width || 0, height: canvas.height || 0})).slice(0, 2),
				svg: Array.from(el.querySelectorAll('svg')).map(svg => ({text: (svg.textContent || '').slice(0, 300), length: svg.outerHTML.length})).slice(0, 2),
				semanticData: chartData(el)
			});
		}
		const controls = Array.from(document.querySelectorAll('input[data-test-id], select[data-test-id], textarea[data-test-id], button[data-test-id]')).map(el => ({
			id: el.getAttribute('data-test-id'),
			tag: el.tagName.toLowerCase(),
			value: el.value || '',
			text: el.innerText || '',
			checked: !!el.checked,
				className: el.className || ''
		}));
		const textComponents = Array.from(document.querySelectorAll('[data-test-id]')).filter(el => {
			const tag = el.tagName.toLowerCase();
			return !['input', 'select', 'textarea', 'button'].includes(tag) && !isChartLike(el);
		}).map(el => ({
			id: el.getAttribute('data-test-id'),
			tag: el.tagName.toLowerCase(),
			text: (el.innerText || '').slice(0, 1000),
			className: el.className || ''
		}));
		const isVisible = el => {
			const style = getComputedStyle(el);
			const rect = el.getBoundingClientRect();
			return style.display !== 'none' && style.visibility !== 'hidden' && Number(style.opacity || 1) > 0 && rect.width > 0 && rect.height > 0;
		};
		const interactiveElements = Array.from(document.querySelectorAll('input, select, textarea, button, [role="button"], [role="tab"], [onclick]')).map(el => {
			const id = el.getAttribute('data-test-id') || '';
			const inputType = (el.getAttribute('type') || '').toLowerCase();
			const groupAncestor = ['checkbox', 'radio'].includes(inputType) ? el.parentElement?.closest('[data-test-id]') : null;
			const role = (el.getAttribute('role') || '').toLowerCase();
			const className = String(el.className || '').toLowerCase();
			const navigation = role === 'tab' || /(^|[-_])(tab|nav)([-_]|$)/i.test(id) || /(^|\\s)(tab|nav)(\\s|$)/i.test(className);
			const parameter = ['input', 'select', 'textarea'].includes(el.tagName.toLowerCase());
			return {id, tag: el.tagName.toLowerCase(), type: inputType, groupId: groupAncestor?.getAttribute('data-test-id') || '', kind: parameter ? 'parameter' : navigation ? 'navigation' : 'command', visible: isVisible(el)};
		});
		return {
			text: document.body.innerText.slice(0, 4000),
			charts,
			controls,
			textComponents,
			interactiveElements
		};
	}''')


def changed_ids(before_items: list[dict[str, Any]], after_items: list[dict[str, Any]]) -> list[str]:
	before = {item.get('id'): item for item in before_items}
	after = {item.get('id'): item for item in after_items}
	ids = sorted({key for key in before.keys() | after.keys() if key})
	return [
		item_id for item_id in ids
		if json.dumps(before.get(item_id), sort_keys = True) != json.dumps(after.get(item_id), sort_keys = True)
	]


def changed_fields(before_items: list[dict[str, Any]], after_items: list[dict[str, Any]], fields: tuple[str, ...]) -> list[str]:
	before = {item.get('id'): {field: item.get(field) for field in fields} for item in before_items}
	after = {item.get('id'): {field: item.get(field) for field in fields} for item in after_items}
	ids = sorted({key for key in before.keys() | after.keys() if key})
	return [item_id for item_id in ids if before.get(item_id) != after.get(item_id)]


def change_summary(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
	changed_charts = changed_ids(before.get('charts', []), after.get('charts', []))
	changed_controls = changed_ids(before.get('controls', []), after.get('controls', []))
	changed_text_components = changed_ids(before.get('textComponents', []), after.get('textComponents', []))
	return {
		'changed_chart_ids': changed_charts,
		'changed_control_ids': changed_controls,
		'changed_text_component_ids': changed_text_components,
		'changed_chart_data_ids': changed_fields(before.get('charts', []), after.get('charts', []), ('semanticData',)),
		'changed_control_value_ids': changed_fields(before.get('controls', []), after.get('controls', []), ('value', 'checked')),
		'changed_text_content_ids': changed_fields(before.get('textComponents', []), after.get('textComponents', []), ('text',))
	}


def interaction_inventory(signatures: list[dict[str, Any]]) -> dict[str, Any]:
	result: dict[str, set[str]] = {'parameter': set(), 'navigation': set(), 'command': set(), 'chart': set()}
	max_uninstrumented = {'parameter': 0, 'navigation': 0, 'command': 0}
	for signature in signatures:
		for item in signature.get('charts', []):
			if item.get('id'):
				result['chart'].add(item['id'])
		for kind in max_uninstrumented:
			items = [item for item in signature.get('interactiveElements', []) if item.get('kind') == kind]
			result[kind].update(item['id'] for item in items if item.get('id'))
			max_uninstrumented[kind] = max(max_uninstrumented[kind], sum(not item.get('id') for item in items))
	return {
		'parameter_control_ids': sorted(result['parameter']),
		'navigation_ids': sorted(result['navigation']),
		'command_ids': sorted(result['command']),
		'chart_ids': sorted(result['chart']),
		'max_uninstrumented_by_kind': max_uninstrumented
	}


def page_interaction_inventory(signature: dict[str, Any]) -> dict[str, Any]:
	visible = [item for item in signature.get('interactiveElements', []) if item.get('visible', True)]
	parameters = [item for item in visible if item.get('kind') == 'parameter']
	return {
		'parameter_controls': [
			{'id': item.get('id', ''), 'key': item.get('groupId') or item.get('id', ''), 'tag': item.get('tag', ''), 'type': item.get('type', '')}
			for item in parameters if item.get('id') or item.get('groupId')
		],
		'navigation_ids': sorted({item['id'] for item in visible if item.get('kind') == 'navigation' and item.get('id')}),
		'command_ids': sorted({item['id'] for item in visible if item.get('kind') == 'command' and item.get('id')}),
		'uninstrumented_parameters': sum(not item.get('id') and not item.get('groupId') for item in parameters),
	}


def safe_screenshot(page: Page, path: Path) -> bool:
	try:
		page.screenshot(path = path, full_page = False, timeout = SCREENSHOT_TIMEOUT_MS)
		return True
	except Exception:
		try:
			page.screenshot(path = path, full_page = False, timeout = 3000)
			return True
		except Exception:
			return False


def screenshot_nonblank(path: Path) -> bool:
	if not path.exists() or path.stat().st_size == 0:
		return False
	with Image.open(path).convert('RGB') as image:
		statistics = ImageStat.Stat(image.resize((min(256, image.width), min(160, image.height))))
		return max(statistics.stddev) >= 1.0


def runtime_state(page: Page) -> dict[str, Any]:
	return page.evaluate(r'''() => {
		const visible = el => {
			const style = getComputedStyle(el);
			const rect = el.getBoundingClientRect();
			return style.display !== 'none' && style.visibility !== 'hidden' && Number(style.opacity) !== 0 && rect.width > 0 && rect.height > 0;
		};
		const selectors = '[role="alert"], [id*="loading" i], [class*="loading" i], [id*="error" i], [class*="error" i]';
		const messages = Array.from(document.querySelectorAll(selectors)).filter(visible).map(el => (el.innerText || el.textContent || '').trim()).filter(Boolean);
		const lines = (document.body.innerText || '').split(/\n+/).map(line => line.trim()).filter(Boolean);
		const fallback = lines.filter(line => /^(unable to load|failed to load|error loading|loading .*data|loading csv|parsing .*data|http 4\d\d)/i.test(line));
		const all = Array.from(new Set([...messages, ...fallback]));
		return {
			body_text_length: (document.body.innerText || '').trim().length,
			visible_loading_messages: all.filter(text => /^(loading|parsing)\b|loading .*data|loading csv/i.test(text)),
			visible_error_messages: all.filter(text => /failed to|unable to|error loading|load error|not found|http 4\d\d/i.test(text)),
			url_normalizations: window.__dasharenaUrlNormalizations || []
		};
	}''')


def data_response_record(response: Any) -> dict[str, Any] | None:
	path = urlparse(response.url).path
	if '/data/' not in path:
		return None
	content_type = response.headers.get('content-type', '')
	return {
		'url': response.url,
		'status': response.status,
		'content_type': content_type,
		'ok': response.ok and path.rstrip('/') != '/data' and 'text/html' not in content_type.lower()
	}


def finalize_report(report: dict[str, Any], diagnostics: dict[str, Any], runtime: dict[str, Any]) -> None:
	data_responses = diagnostics['data_responses']
	data_failures = [item for item in data_responses if not item['ok']] + diagnostics['failed_data_requests']
	fatal_console_errors = [
		message for message in diagnostics['console_errors']
		if re.search(r'\b(referenceerror|typeerror|syntaxerror|uncaught|data loading error|failed to load|unable to load)\b', message, re.I)
	]
	failed_critical_requests = [
		item for item in diagnostics['failed_requests']
		if item.get('resource_type') == 'script'
	]
	renderability_checks = {
		'navigation_ok': diagnostics.get('navigation_ok', False),
		'main_response_ok': 200 <= diagnostics.get('main_response_status', 0) < 400,
		'initial_screenshot_ok': diagnostics.get('initial_screenshot_ok', False),
		'initial_screenshot_nonblank': diagnostics.get('initial_screenshot_nonblank', False),
		'body_nonempty': runtime.get('body_text_length', 0) > 0,
		'no_page_errors': not diagnostics['page_errors'],
		'no_fatal_console_errors': not fatal_console_errors,
		'critical_resources_ok': not failed_critical_requests,
		'data_requests_ok': not data_failures,
		'no_visible_runtime_errors': not runtime.get('visible_error_messages'),
		'not_stuck_loading': not runtime.get('visible_loading_messages')
	}
	report['renderability_checks'] = renderability_checks
	report['renderable'] = all(renderability_checks.values())
	steps = report.get('steps', [])
	failed_steps = [item['index'] for item in steps if item.get('status') != 'ok']
	ineffective_steps = [
		item['index'] for item in steps
		if item.get('status') == 'ok' and not item.get('changed_chart_ids') and not item.get('changed_text_component_ids')
	]
	missing_page_screenshots = [
		item['index'] for item in steps
		if item.get('is_switch_tab') and not item.get('page_screenshot')
	]
	missing_step_screenshots = [
		item['index'] for item in steps
		if item.get('status') == 'ok' and not item.get('step_screenshot_ok')
	]
	report['replayability_checks'] = {
		'trajectory_valid': report.get('trajectory_valid', False),
		'all_steps_executed': not failed_steps,
		'all_step_screenshots_captured': not missing_step_screenshots,
		'all_page_screenshots_captured': not missing_page_screenshots,
		'failed_step_indices': failed_steps,
		'ineffective_step_indices': ineffective_steps,
		'missing_step_screenshot_indices': missing_step_screenshots,
		'missing_page_screenshot_step_indices': missing_page_screenshots,
		'successful_steps': len(steps) - len(failed_steps),
		'total_steps': len(steps)
	}
	report['replayable'] = report['renderable'] and report.get('trajectory_valid', False) and not failed_steps and not missing_step_screenshots and not missing_page_screenshots
	report['diagnostics'] = {
		**diagnostics,
		**runtime,
		'fatal_console_errors': fatal_console_errors,
		'failed_critical_requests': failed_critical_requests,
		'data_request_count': len(data_responses) + len(diagnostics['failed_data_requests']),
		'data_failures': data_failures
	}
	report.pop('trajectory_valid', None)


def chart_click(page: Page, target: str, datum: dict[str, Any] | None = None) -> None:
	target = normalize_target(target)
	locator = page.locator(selector(target))
	box = locator.bounding_box()
	if box is None:
		raise RuntimeError(f'missing target {target}')
	point = page.evaluate('''({id, datum}) => {
		const el = document.querySelector(`[data-test-id="${id}"]`);
		const inst = window.echarts && window.echarts.getInstanceByDom(el);
		if (!inst) return null;
		const opt = inst.getOption();
		if (!opt) return null;
		const series = opt.series || [];
		for (let si = 0; si < series.length; si++) {
			const data = Array.isArray(series[si].data) ? series[si].data : [];
			for (let di = 0; di < data.length; di++) {
				const item = data[di];
				const name = item && typeof item === 'object' ? item.name : null;
				const value = item && typeof item === 'object' ? item.value : item;
				if (datum && datum.name && String(name) !== String(datum.name)) continue;
				try {
					const pos = inst.convertToPixel({seriesIndex: si}, Array.isArray(value) ? value : [di, value]);
					if (Array.isArray(pos) && Number.isFinite(pos[0]) && Number.isFinite(pos[1])) return pos;
				} catch (e) {}
			}
		}
		return null;
	}''', {'id': target, 'datum': datum or {}})
	if point:
		page.mouse.click(box['x'] + point[0], box['y'] + point[1])
	else:
		page.mouse.click(box['x'] + box['width'] * 0.5, box['y'] + box['height'] * 0.5)


def chart_brush(page: Page, target: str) -> None:
	target = normalize_target(target)
	box = page.locator(selector(target)).bounding_box()
	if box is None:
		raise RuntimeError(f'missing target {target}')
	x1 = box['x'] + box['width'] * 0.25
	y1 = box['y'] + box['height'] * 0.3
	x2 = box['x'] + box['width'] * 0.75
	y2 = box['y'] + box['height'] * 0.75
	page.mouse.move(x1, y1)
	page.mouse.down()
	page.mouse.move(x2, y2, steps = 12)
	page.mouse.up()


def chart_click_via_handler(page: Page, target: str, datum: dict[str, Any] | None = None) -> dict[str, Any]:
	target = normalize_target(target)
	result = page.evaluate(r'''({id, datum}) => {
		const el = document.querySelector(`[data-test-id="${id}"]`);
		const inst = window.echarts && window.echarts.getInstanceByDom(el);
		if (!inst) throw new Error(`missing ECharts instance: ${id}`);
		const handlers = (inst._$handlers && inst._$handlers.click) || [];
		if (!handlers.length) throw new Error(`chart has no registered click handler: ${id}`);
		const wanted = Object.values(datum || {}).filter(value => ['string', 'number', 'boolean'].includes(typeof value)).map(String);
		const option = inst.getOption() || {};
		const series = option.series || [];
		const axisValues = (axis, index) => {
			const values = axis && axis[0] && Array.isArray(axis[0].data) ? axis[0].data : [];
			const item = values[index];
			return item && typeof item === 'object' ? item.value : item;
		};
		let selected = null;
		for (let seriesIndex = 0; seriesIndex < series.length && !selected; seriesIndex++) {
			const rows = Array.isArray(series[seriesIndex].data) ? series[seriesIndex].data : [];
			for (let dataIndex = 0; dataIndex < rows.length; dataIndex++) {
				const data = rows[dataIndex];
				const itemName = data && typeof data === 'object' && !Array.isArray(data) ? data.name : null;
				const value = data && typeof data === 'object' && !Array.isArray(data) && 'value' in data ? data.value : data;
				const xIndex = Array.isArray(value) && Number.isInteger(value[0]) ? value[0] : dataIndex;
				const yIndex = Array.isArray(value) && Number.isInteger(value[1]) ? value[1] : dataIndex;
				const xName = axisValues(option.xAxis, xIndex);
				const yName = axisValues(option.yAxis, yIndex);
				const name = itemName ?? xName ?? yName ?? null;
				const haystack = [];
				const collect = item => {
					if (Array.isArray(item)) item.forEach(collect);
					else if (item && typeof item === 'object') Object.values(item).forEach(collect);
					else if (item !== null && item !== undefined) haystack.push(String(item));
				};
				collect(data);
				collect(xName);
				collect(yName);
				if (!wanted.length || wanted.some(value => haystack.includes(value))) {
					selected = {seriesIndex, dataIndex, series: series[seriesIndex], data, name, value};
					break;
				}
			}
		}
		if (!selected) throw new Error(`datum not found in chart data: ${JSON.stringify(datum || {})}`);
		const params = {
			componentType: 'series', componentSubType: selected.series.type || '',
			seriesType: selected.series.type || '', seriesIndex: selected.seriesIndex,
			seriesName: selected.series.name || '', name: selected.name || wanted[0] || '',
			dataIndex: selected.dataIndex, data: selected.data, value: selected.value,
			event: {event: {type: 'click'}},
		};
		for (const handler of handlers) handler.h.call(handler.ctx || inst, params);
		return {handler_count: handlers.length, matched_name: params.name, matched_value: params.value, data_index: params.dataIndex, series_index: params.seriesIndex};
	}''', {'id': target, 'datum': datum or {}})
	return {'chart_click_probe': result}


def execute_step(page: Page, step: dict[str, Any], chart_click_mode: str = 'physical') -> dict[str, Any]:
	target = normalize_target(step['target'])
	action = step['type']
	if action in {'control.click', 'dom.click'}:
		page.click(selector(target))
	elif action == 'control.set':
		page.locator(selector(target)).evaluate(
			'''(el, value) => {
				if (el.tagName.toLowerCase() === 'select') {
					const options = Array.from(el.options);
					const match = options.find(option => String(option.value) === String(value) || option.textContent.trim() === String(value));
					if (!match) throw new Error(`invalid select value: ${value}`);
					el.value = match.value;
				} else {
					el.value = value;
				}
				el.dispatchEvent(new Event('input', {bubbles: true}));
				el.dispatchEvent(new Event('change', {bubbles: true}));
			}''',
			step['value']
		)
	elif action == 'control.type':
		page.fill(selector(target), str(step['value']))
		page.locator(selector(target)).evaluate(
			'''el => {
				el.dispatchEvent(new Event('input', {bubbles: true}));
				el.dispatchEvent(new Event('change', {bubbles: true}));
			}'''
		)
	elif action == 'chart.click':
		if chart_click_mode == 'handler':
			return chart_click_via_handler(page, target, step.get('datum'))
		chart_click(page, target, step.get('datum'))
	elif action == 'chart.brush':
		chart_brush(page, target)
	else:
		raise RuntimeError(f'unsupported action {action}')
	return {}


def execute_trajectory(
	url: str,
	trajectory_path: Path,
	out_dir: Path,
	viewport: dict[str, int] | None = None,
	data_dir: Path | None = None,
	include_state_snapshots: bool = False,
	chart_click_mode: str = 'physical',
) -> dict[str, Any]:
	out_dir.mkdir(parents = True, exist_ok = True)
	viewport = viewport or {'width': 1440, 'height': 900}
	report: dict[str, Any] = {'url': url, 'steps': [], 'trajectory_valid': False}
	diagnostics: dict[str, Any] = {
		'navigation_ok': False,
		'main_response_status': 0,
		'initial_screenshot_ok': False,
		'initial_screenshot_nonblank': False,
		'page_errors': [],
		'console_errors': [],
		'failed_requests': [],
		'failed_data_requests': [],
		'data_responses': []
	}
	try:
		trajectory = read_json(trajectory_path)
		validate_trajectory(trajectory)
		report['trajectory_valid'] = True
	except Exception as exc:
		trajectory = {'steps': []}
		diagnostics['trajectory_error'] = str(exc)

	with sync_playwright() as p:
		browser = p.chromium.launch(args = ['--proxy-bypass-list=<-loopback>'])
		context = browser.new_context(viewport = viewport)
		def route_request(route) -> None:
			data_path = data_resource(route.request.url, data_dir)
			if data_path is not None:
				diagnostics.setdefault('data_substitutions', []).append({'url': route.request.url, 'file': data_path.name})
				route.fulfill(status = 200, content_type = 'text/csv', body = data_path.read_bytes())
				return
			resource = vendor_resource(route.request.url)
			if resource is None:
				route.continue_()
				return
			path, content_type = resource
			diagnostics.setdefault('vendor_substitutions', []).append(route.request.url)
			route.fulfill(status = 200, content_type = content_type, body = path.read_bytes())
		context.route('**/*', route_request)
		context.add_init_script(URL_NORMALIZATION_SCRIPT)
		page = context.new_page()
		page.set_default_timeout(5000)
		page.set_default_navigation_timeout(10000)
		page.on('pageerror', lambda exc: diagnostics['page_errors'].append(str(exc)))
		page.on('console', lambda message: diagnostics['console_errors'].append(message.text) if message.type == 'error' else None)
		page.on('requestfailed', lambda request: diagnostics['failed_requests'].append({'url': request.url, 'resource_type': request.resource_type, 'error': str(request.failure or '')}))
		page.on('requestfailed', lambda request: diagnostics['failed_data_requests'].append({'url': request.url, 'error': str(request.failure or ''), 'ok': False}) if '/data/' in urlparse(request.url).path else None)
		page.on('response', lambda response: diagnostics['data_responses'].append(record) if (record := data_response_record(response)) else None)
		try:
			response = page.goto(url, wait_until = 'commit', timeout = 10000)
			diagnostics['navigation_ok'] = True
			diagnostics['main_response_status'] = response.status if response else 200
			page.wait_for_timeout(INITIAL_WAIT_MS)
		except Exception as exc:
			diagnostics['navigation_error'] = str(exc)
		initial_path = out_dir / 'initial.png'
		diagnostics['initial_screenshot_ok'] = safe_screenshot(page, initial_path)
		diagnostics['initial_screenshot_nonblank'] = screenshot_nonblank(initial_path)
		try:
			before = page_signature(page)
		except Exception as exc:
			before = {'charts': [], 'controls': [], 'textComponents': [], 'interactiveElements': []}
			diagnostics['signature_error'] = str(exc)
		signatures = [before]
		current_page_id = '__initial__'
		report['page_states'] = [{
			'page_id': current_page_id,
			'entered_at_step': 0,
			**page_interaction_inventory(before),
		}]

		for index, step in enumerate(trajectory['steps'], start = 1):
			item = {'index': index, 'type': step['type'], 'target': step['target'], 'intent': step['intent'], 'expected_change': step['expected_change'], 'is_switch_tab': bool(step.get('is_switch_tab')), 'page_id': current_page_id}
			try:
				action_metadata = execute_step(page, step, chart_click_mode = chart_click_mode)
				page.wait_for_timeout(WAIT_MS)
				after = page_signature(page)
				signatures.append(after)
				item['step_screenshot_ok'] = safe_screenshot(page, out_dir / f'step_{index:02d}.png')
				if step.get('is_switch_tab'):
					current_page_id = step['target']
					report['page_states'].append({
						'page_id': current_page_id,
						'entered_at_step': index,
						**page_interaction_inventory(after),
					})
					page_path = out_dir / f'page_{index:02d}_{step["target"]}.png'
					if safe_screenshot(page, page_path):
						item['page_screenshot'] = page_path.name
				item.update({'status': 'ok', **change_summary(before, after)})
				item.update(action_metadata)
				if include_state_snapshots:
					item['before_state'] = before
					item['after_state'] = after
				before = after
			except Exception as exc:
				item.update({
					'status': 'error',
					'error': str(exc),
					'changed_chart_ids': [],
					'changed_control_ids': [],
					'changed_text_component_ids': [],
					'changed_chart_data_ids': [],
					'changed_control_value_ids': [],
					'changed_text_content_ids': []
				})
			report['steps'].append(item)
		report['interaction_inventory'] = interaction_inventory(signatures)
		try:
			runtime = runtime_state(page)
		except Exception as exc:
			runtime = {}
			diagnostics['runtime_state_error'] = str(exc)
		browser.close()

	finalize_report(report, diagnostics, runtime)
	write_json(out_dir / 'trajectory_report.json', report)
	return report
