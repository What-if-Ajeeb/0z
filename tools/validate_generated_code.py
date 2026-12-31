#!/usr/bin/env python3
"""Externally execute/compile generated Python and Rust records from the v2 dataset.

For every record in the python/rust domains, extract the relevant code and compare
actual output/return value against the answer stated in the record. Results are
written to JSON with aggregate and per-task-type counts and failure details.
"""
import ast
import json
import re
import subprocess
import sys
import tempfile
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

DATASET = sys.argv[1] if len(sys.argv) > 1 else "data/processed/0z-original-v2"
OUT = os.path.join(DATASET, "code_validation.json")
CODE_RE = re.compile(r"```(?:python|rust)\n(.*?)```", re.S)


def blocks(text):
    return CODE_RE.findall(text)


def parse_expected_stdout(answer):
    # Patterns used by generator answers.
    patterns = [
        r"code prints (.*?)\.\s*$",
        r"fixed code prints (.*?)\.\s*$",
        r"fixed program prints (.*?)\.\s*$",
        r"This prints (.*?)\.\s*$",
        r"It prints (.*?)\.\s*$",
    ]
    for pat in patterns:
        m = re.search(pat, answer, re.I | re.S)
        if m:
            val = m.group(1).strip()
            if val.startswith("`") and val.endswith("`"):
                val = val[1:-1]
            if val.startswith('"') and val.endswith('"'):
                val = val[1:-1]
            if val.startswith("'") and val.endswith("'"):
                val = val[1:-1]
            return val
    return None


def parse_returns(answer):
    m = re.search(r"returns (.*?)\.\s*$", answer, re.S)
    if not m:
        return None
    return m.group(1).strip().strip("`")


def run_python(code, timeout=30):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
        path = f.name
    try:
        p = subprocess.run(
            [sys.executable, "-I", path],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return p.returncode, p.stdout.strip(), p.stderr.strip()
    except subprocess.TimeoutExpired:
        return -1, "", "timeout"
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def check_python_call(code, call_expr, expected_text):
    ns = {}
    try:
        exec(compile(code, "<generated>", "exec"), ns)
        call_expr = call_expr.strip().strip("`")
        m = re.match(r"^([A-Za-z_]\w*\(.*\))$", call_expr, re.S)
        if not m:
            return False, f"cannot parse call expression: {call_expr!r}"
        expr = call_expr
        # Evaluate only a simple function call in the exec namespace.
        tree = ast.parse(expr, mode="eval")
        if not isinstance(tree.body, ast.Call):
            return False, f"not a call: {expr!r}"
        value = eval(compile(tree, "<call>", "eval"), ns)
        # Normalise comparison to the textual literal in the answer.
        expected_text = expected_text.strip()
        if isinstance(value, list):
            actual = repr(value)
            expected_norm = expected_text.replace(" ", "")
            actual_norm = actual.replace(" ", "")
            ok = actual_norm == expected_norm
        else:
            ok = str(value) == expected_text
            actual = repr(value)
        return ok, f"actual={actual!r} expected={expected_text!r}"
    except Exception as e:
        return False, f"python error: {e!r}"


def check_rust(code, expected, extra_main=None, expect_compile_fail=False):
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "main.rs")
        exe = os.path.join(d, "main")
        if extra_main is not None:
            code = code + "\n" + extra_main
        with open(src, "w") as f:
            f.write(code)
        cp = subprocess.run(
            ["rustc", "--edition=2021", "-Awarnings", "-o", exe, src],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if cp.returncode != 0:
            if expect_compile_fail:
                return True, "compile failed as expected"
            return False, "compile error: " + cp.stderr.strip()[:300]
        if expect_compile_fail:
            return False, "compiled but failure was expected"
        try:
            rp = subprocess.run([exe], capture_output=True, text=True, timeout=5)
        except subprocess.TimeoutExpired:
            return False, "runtime timeout"
        if rp.returncode != 0:
            return False, "runtime error: " + rp.stderr.strip()[:300]
        actual = rp.stdout.strip()
        ok = actual == expected
        return ok, f"actual={actual!r} expected={expected!r}"


def validate_record(rec):
    t = rec["task_type"]
    dom = rec["domain"]
    msgs = rec["messages"]
    user0 = msgs[0]["content"]
    final = msgs[-1]["content"]
    checks = []  # (name, ok, detail)

    if dom == "python":
        if t in (
            "python_loop_trace",
            "python_slice_trace",
            "python_comprehension_trace",
            "python_dict_trace",
            "python_string_trace",
            "python_string_methods",
            "python_sort_trace",
            "python_list_mutation",
            "python_explain",
            "python_function_branch",
            "python_boolean_trace",
            "python_while_loop_trace",
            "python_nested_loop_trace",
        ):
            code = blocks(user0)[0]
            expected = parse_expected_stdout(final)
            if expected is None:
                return dom, t, [(t, False, "no expected output parsed")]
            # For explain, expected is the final number printed after "prints N".
            if t == "python_explain":
                m = re.search(r"prints (\S+)\.?$", final)
                expected = m.group(1).rstrip(".") if m else expected
            rc, out, err = run_python(code)
            ok = rc == 0 and (out == expected or f"It prints {out}." == expected)
            checks.append((t, ok, f"rc={rc} actual={out!r} expected={expected!r} err={err[:200]!r}"))
        elif t in ("python_debug_slice", "python_debug_off_by_one", "python_debug_accumulator"):
            code = blocks(final)[0]
            expected = parse_expected_stdout(final)
            if t == "python_debug_off_by_one":
                m = re.search(r"the output is (-?\d+)", final)
                expected = m.group(1) if m else expected
            rc, out, err = run_python(code)
            ok = rc == 0 and out == expected
            checks.append((t, ok, f"rc={rc} actual={out!r} expected={expected!r} err={err[:200]!r}"))
            # Confirm buggy prompt code runs and differs (for slice/accumulator/off-by-one).
            buggy = blocks(user0)[0]
            rc2, out2, _ = run_python(buggy)
            premise_ok = rc2 == 0 and out2 != expected
            checks.append((t + "_buggy_premise", premise_ok, f"buggy_output={out2!r}"))
        elif t == "python_code_writing":
            code = blocks(final)[0]
            call = re.search(r"`([A-Za-z_]\w*\([^`]*\))` returns", final)
            expected = parse_returns(final)
            if not call or expected is None:
                checks.append((t, False, "cannot parse call/expected"))
            else:
                ok, detail = check_python_call(code, call.group(1), expected)
                checks.append((t, ok, detail))
        elif t == "python_multi_turn_code":
            # Each assistant turn has a code block and stated return for the same input.
            for i, m in enumerate(msgs):
                if m["role"] != "assistant":
                    continue
                cblocks = blocks(m["content"])
                call = re.search(r"For (\[[^\]]*\]), it (?:now )?returns (\[[^\]]*\])\.", m["content"])
                if not cblocks or not call:
                    checks.append((f"{t}_turn{i}", False, "cannot parse code/call"))
                    continue
                arg = call.group(1)
                expected = call.group(2)
                ok, detail = check_python_call(cblocks[0], f"double_all({arg})", expected)
                checks.append((f"{t}_turn{i}", ok, detail))
        else:
            checks.append((t, False, "unhandled python task type"))
    elif dom == "rust":
        if t == "rust_debug_missing_mut":
            buggy = blocks(user0)[0]
            fixed = blocks(final)[0]
            expected = parse_expected_stdout(final)
            ok_buggy, _ = check_rust(buggy, "", expect_compile_fail=True)
            ok_fixed, detail = check_rust(fixed, expected)
            checks.append((t + "_buggy_fails_compile", ok_buggy, "expected compile failure"))
            checks.append((t, ok_fixed, detail))
        elif t == "rust_debug_off_by_one":
            buggy = blocks(user0)[0]
            fixed = blocks(final)[0]
            # parse fixed expected: last "fixed code prints N."
            m = re.search(r"fixed code prints (.*?)\.\s*$", final)
            expected = m.group(1).strip() if m else None
            m2 = re.search(r"buggy code prints (.*?);", final)
            buggy_expected = m2.group(1).strip() if m2 else None
            ok_fixed, detail = check_rust(fixed, expected)
            ok_buggy, detail2 = check_rust(buggy, buggy_expected)
            checks.append((t + "_buggy_premise", ok_buggy, detail2))
            checks.append((t, ok_fixed, detail))
        elif t == "rust_multi_turn_code":
            for i, m in enumerate(msgs):
                if m["role"] != "assistant":
                    continue
                cblocks = blocks(m["content"])
                call = re.search(
                    r"For &\[([^\]]*)\], it (?:now )?returns (-?\d+)\.", m["content"]
                ) or re.search(
                    r"Calling `sum_even\(&\[([^\]]*)\]\)` returns (-?\d+)\.", m["content"]
                )
                if not cblocks or not call:
                    checks.append((f"{t}_turn{i}", False, "cannot parse code/call"))
                    continue
                arg = call.group(1)
                expected = call.group(2)
                harness = f'fn main() {{ println!("{{}}", sum_even(&[{arg}])); }}'
                ok, detail = check_rust(cblocks[0], expected, extra_main=harness)
                checks.append((f"{t}_turn{i}", ok, detail))
        elif t in (
            "rust_loop_trace",
            "rust_iterator_trace",
            "rust_option_trace",
            "rust_string_trace",
            "rust_vec_trace",
            "rust_explain",
            "rust_exclusive_range",
            "rust_iterator_map_trace",
            "rust_iterator_count_trace",
            "rust_result_trace",
            "rust_ownership_explain",
            "rust_slice_trace",
            "rust_string_push_trace",
            "rust_string_split_trace",
            "rust_sort_reverse_trace",
            "rust_struct_trace",
        ):
            code = blocks(user0)[0]
            expected = parse_expected_stdout(final)
            if t in ("rust_explain",):
                m = re.search(r"code prints (.*?)\.\s*$", final)
                expected = m.group(1).strip() if m else expected
            if expected is None:
                checks.append((t, False, "no expected output parsed"))
            else:
                ok, detail = check_rust(code, expected)
                checks.append((t, ok, detail))
        else:
            checks.append((t, False, "unhandled rust task type"))
    else:
        checks.append((t, False, "unexpected domain"))
    return dom, t, checks


def main():
    records = []
    for split in ("train", "val", "test"):
        with open(os.path.join(DATASET, f"{split}.jsonl")) as f:
            for line in f:
                x = json.loads(line)
                x["_split"] = split
                if x["domain"] in ("python", "rust"):
                    records.append(x)

    results = []
    # Python is fast; Rust compiles are parallelized.
    with ThreadPoolExecutor(max_workers=8) as ex:
        for dom, t, checks in ex.map(validate_record, records):
            results.append((dom, t, checks))

    agg = Counter()
    ok_agg = Counter()
    pair_agg = Counter()
    pair_ok = Counter()
    failures = []
    for dom, t, checks in results:
        for name, ok, detail in checks:
            agg[name] += 1
            ok_agg[name] += int(ok)
            pair_agg[dom] += 1
            pair_ok[dom] += int(ok)
            if not ok:
                failures.append({"domain": dom, "task_type": t, "check": name, "detail": detail})

    report = {
        "dataset": DATASET,
        "python_version": sys.version.split()[0],
        "toolchains": {
            "python": sys.version.split()[0],
            "rustc": subprocess.run(["rustc", "--version"], capture_output=True, text=True).stdout.strip(),
        },
        "records_checked": len(records),
        "checks_total": sum(agg.values()),
        "checks_passed": sum(ok_agg.values()),
        "checks_failed": sum(agg.values()) - sum(ok_agg.values()),
        "by_domain": {
            d: {"checks": pair_agg[d], "passed": pair_ok[d], "failed": pair_agg[d] - pair_ok[d]}
            for d in sorted(pair_agg)
        },
        "by_check": {
            k: {"checks": agg[k], "passed": ok_agg[k], "failed": agg[k] - ok_agg[k]}
            for k in sorted(agg)
        },
        "failures": failures[:500],
        "note": (
            "External validation executes generated Python snippets with Python -I and compiles/runs "
            "generated Rust snippets with rustc --edition=2021. It checks deterministic trace/debug "
            "outputs, code-writing return values, and buggy-code premises where applicable. "
            "Records with multi-turn chains check each assistant code turn independently. "
            "It does not prove semantic completeness of explanations or all possible inputs."
        ),
    }
    with open(OUT, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: report[k] for k in (
        "records_checked", "checks_total", "checks_passed", "checks_failed", "by_domain"
    )}, indent=2))
    print("failures:", len(failures))
    for fail in failures[:25]:
        print(" ", fail)


if __name__ == "__main__":
    main()
