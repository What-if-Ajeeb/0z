#!/usr/bin/env python3
"""Run actual production CLI chat/generate probes for P7.1 (read-only)."""
import json, os, subprocess, sys

ROOT = '/root/0z'
OUT = 'checkpoints/experiments/p7-1-variant-a-audit/raw/cli_probes.json'
A = 'checkpoints/experiments/p7-data-mixture/variant_a/checkpoints/p7-variant-a-final.0z'
VOCAB = 'data/tokenized/0z-original-v2.0ztok'
PROMPTS = ['hi', 'Hello', '2+8-5', 'What is red?', 'Who are you?', 'tum kon ho']
ZERO = os.path.join(ROOT, 'target/release/0z')

def parse_chat(stdout):
    # Non-TTY piped stdin does not echo input. Output shape:
    # banner\n(model...)\nyou> [optional thinking lines]0z> content\nyou>
    idx = stdout.find('you> ')
    rest = stdout[idx + len('you> '):] if idx >= 0 else stdout
    # Remove the final prompt after the response.
    if rest.endswith('\nyou> '):
        rest = rest[:-len('\nyou> ')]
    elif '\nyou> ' in rest:
        rest = rest.rsplit('\nyou> ', 1)[0]
    if '0z> ' in rest:
        before, after = rest.split('0z> ', 1)
    else:
        before, after = '', rest
    after = after.rstrip('\n')
    lines = before.rstrip('\n').splitlines() if before.strip() else []
    truncated = any(line.startswith('[thinking truncated') for line in lines)
    lines = [line for line in lines if not line.startswith('[thinking truncated')]
    if lines and lines[0].startswith('[thinking] '):
        lines[0] = lines[0][len('[thinking] '):]
        thinking = '\n'.join(lines)
    elif lines:
        thinking = '\n'.join(lines)
    else:
        thinking = None
    return thinking, after

def run_chat(model, prompt, extra):
    cmd = [ZERO, 'chat', '--model', model, '--vocab', VOCAB] + extra
    p = subprocess.run(cmd, input=(prompt + '\nexit\n').encode(), cwd=ROOT,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
    out = p.stdout.decode('utf-8', 'replace')
    err = p.stderr.decode('utf-8', 'replace')
    r = subprocess.run(cmd, input=(prompt + '\nexit\n').encode(), cwd=ROOT,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
    parsed_think, parsed_content = parse_chat(out)
    return {
        'cmd': cmd, 'prompt': prompt, 'returncode': p.returncode, 'stdout': out, 'stderr': err,
        'deterministic_repeat': out == r.stdout.decode('utf-8', 'replace'),
        'parsed_thinking': parsed_think, 'parsed_content': parsed_content,
        'parsed_thinking_truncated_warning': '[thinking truncated' in out,
    }

def run_generate(model, prompt, extra):
    cmd = [ZERO, 'generate', '--model', model, '--vocab', VOCAB, '--prompt', prompt] + extra
    p = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
    return {'cmd': cmd, 'prompt': prompt, 'returncode': p.returncode,
            'stdout': p.stdout.decode('utf-8', 'replace'), 'stderr': p.stderr.decode('utf-8', 'replace')}

out = {'binary': ZERO, 'model': A, 'vocab': VOCAB, 'chat': [], 'generate': [], 'cli_defaults_source_notes': {
    'chat_default_max_new': 48, 'generate_default_max_new': 64,
    'default_sampler': {'temperature': 0.8, 'top_k': 40, 'top_p': 0.9, 'repetition_penalty': 1.0, 'seed': 42},
    'chat_default_thinking': False,
}}
for prompt in PROMPTS:
    out['chat'].append({'condition': 'default_cli_sampling', **run_chat(A, prompt, [])})
    out['chat'].append({'condition': 'greedy_64', **run_chat(A, prompt, ['--temperature', '0', '--max-new', '64'])})
    out['chat'].append({'condition': 'thinking_greedy_64', **run_chat(A, prompt, ['--thinking', '--temperature', '0', '--max-new', '64'])})
    out['generate'].append({'condition': 'default_cli_sampling', **run_generate(A, prompt, [])})
    out['generate'].append({'condition': 'greedy_64', **run_generate(A, prompt, ['--temperature', '0', '--max-new', '64'])})
os.makedirs(os.path.dirname(os.path.join(ROOT, OUT)), exist_ok=True)
with open(os.path.join(ROOT, OUT), 'w') as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
print('wrote', OUT, 'chat probes', len(out['chat']), 'generate probes', len(out['generate']))
