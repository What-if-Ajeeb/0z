use zero_core::Rng;

use super::{ascii_word, assistant, int_list, multi, pick_names, qa, rr, user, Content};

pub(super) const FAMILIES: usize = 19;

pub(super) fn variant(variant: usize, rng: &mut Rng) -> Option<Content> {
    match variant % FAMILIES {
        0 => {
            let start = rr(rng, 0, 12);
            let end = start + rr(rng, 4, 18);
            let step = rr(rng, 1, 4);
            let ans: i64 = (start..end).step_by(step as usize).sum();
            Some(qa(
                "python_loop_trace",
                "easy",
                format!(
                    "What does this Python code print?\n\n```python\ntotal = 0\nfor i in range({start}, {end}, {step}):\n    total += i\nprint(total)\n```"
                ),
                format!("It prints {ans}."),
                Some(format!(
                    "range({start}, {end}, {step}) yields the integers from {start} up to but not including {end} in steps of {step}; their sum is {ans}."
                )),
            ))
        }
        1 => {
            let len = rr(rng, 5, 9) as usize;
            let vals: Vec<i64> = (0..len).map(|_| rr(rng, -9, 25)).collect();
            let mut start = rr(rng, 0, len as i64 - 3) as usize;
            let mut end = start + rr(rng, 2, (len - start) as i64) as usize;
            if end > vals.len() {
                end = vals.len();
            }
            if rng.gen_range(2) == 0 {
                start = start.min(len - 2);
                end = end.max(start + 1);
                let sliced = &vals[start..end];
                Some(qa(
                    "python_slice_trace",
                    "medium",
                    format!(
                        "What does this Python code print?\n\n```python\nvals = {}\nprint(vals[{start}:{end}])\n```",
                        int_list(&vals)
                    ),
                    format!("It prints {}.", int_list(sliced)),
                    Some(format!(
                        "The slice [{start}:{end}] includes index {start} through {} (the end index is exclusive), producing {}.",
                        end - 1,
                        int_list(sliced)
                    )),
                ))
            } else {
                let sliced: Vec<i64> = vals.iter().rev().copied().collect();
                Some(qa(
                    "python_slice_trace",
                    "medium",
                    format!(
                        "What does this Python code print?\n\n```python\nvals = {}\nprint(vals[::-1])\n```",
                        int_list(&vals)
                    ),
                    format!("It prints {}.", int_list(&sliced)),
                    Some("A slice with step -1 reverses the list.".to_string()),
                ))
            }
        }
        2 => {
            let a = rr(rng, 1, 6);
            let b = a + rr(rng, 6, 12);
            let k = rr(rng, 2, 4);
            let squares: Vec<i64> = (a..b).filter(|x| x % k == 0).map(|x| x * x).collect();
            Some(qa(
                "python_comprehension_trace",
                "medium",
                format!(
                    "What does this Python code print?\n\n```python\nsquares = [x * x for x in range({a}, {b}) if x % {k} == 0]\nprint(squares)\n```"
                ),
                format!("It prints {}.", int_list(&squares)),
                Some(format!(
                    "The values in range({a}, {b}) divisible by {k} are {}; squaring them gives {}.",
                    int_list(&(a..b).filter(|x| x % k == 0).collect::<Vec<_>>()),
                    int_list(&squares)
                )),
            ))
        }
        3 => {
            let alpha = rr(rng, 1, 20);
            let beta = rr(rng, 1, 20);
            let gamma = rr(rng, 1, 20);
            let delta = rr(rng, 2, 9);
            let new_alpha = alpha + delta;
            let total = new_alpha + beta + gamma;
            Some(qa(
                "python_dict_trace",
                "hard",
                format!(
                    "What does this Python code print?\n\n```python\ninventory = {{\"alpha\": {alpha}, \"beta\": {beta}, \"gamma\": {gamma}}}\ninventory[\"alpha\"] += {delta}\nprint(inventory[\"alpha\"], sum(inventory.values()))\n```"
                ),
                format!("It prints {new_alpha} {total}."),
                Some(format!(
                    "inventory[\"alpha\"] is updated to {alpha} + {delta} = {new_alpha}. The values sum to {new_alpha} + {beta} + {gamma} = {total}."
                )),
            ))
        }
        4 => {
            let word = ascii_word(rng);
            let op = rng.gen_range(4);
            let (code, out, why) = match op {
                0 => (
                    format!("word = \"{word}\"\nprint(word[::-1].upper())"),
                    word.chars().rev().collect::<String>().to_uppercase(),
                    "Reversing then uppercasing gives the printed string.",
                ),
                1 => {
                    let needle = if word.contains('a') { 'a' } else { 'e' };
                    (
                        format!("word = \"{word}\"\nprint(word.count(\"{needle}\"))"),
                        word.matches(needle).count().to_string(),
                        "str.count returns the number of non-overlapping occurrences.",
                    )
                }
                2 => (
                    format!("word = \"{word}\"\nprint(word[:3], len(word))"),
                    format!("{} {}", &word[..3.min(word.len())], word.len()),
                    "Slice [:3] keeps the first three characters; len gives the length.",
                ),
                _ => (
                    format!("word = \"{word}\"\nprint(word.replace(\"a\", \"o\"))"),
                    word.replace('a', "o"),
                    "str.replace returns a copy with a replaced by o.",
                ),
            };
            Some(qa(
                "python_string_trace",
                "easy",
                format!("What does this Python code print?\n\n```python\n{code}\n```"),
                format!("It prints {out}."),
                Some(why.to_string()),
            ))
        }
        5 => {
            let add = rr(rng, 1, 12);
            let mul = rr(rng, 2, 5);
            let n = rr(rng, 3, 25);
            let ans = n * mul + add;
            Some(qa(
                "python_explain",
                "medium",
                format!(
                    "Explain what this Python code computes, then state the printed result.\n\n```python\ndef transform(x):\n    return x * {mul} + {add}\n\nresult = transform({n})\nprint(result)\n```"
                ),
                format!(
                    "The function transform multiplies its input by {mul} and adds {add}. For x = {n}, that is {n} * {mul} + {add} = {ans}, so the code prints {ans}."
                ),
                Some(format!(
                    "{n} * {mul} = {}; {} + {add} = {ans}.",
                    n * mul,
                    n * mul
                )),
            ))
        }
        6 => {
            let len = rr(rng, 4, 6);
            let vals: Vec<i64> = (0..len).map(|_| rr(rng, -5, 20)).collect();
            let d = rr(rng, 1, 20);
            let mut out = vals.clone();
            out.push(d);
            out.remove(0);
            let popped = out.pop().unwrap_or(d);
            Some(qa(
                "python_list_mutation",
                "medium",
                format!(
                    "What does this Python code print?\n\n```python\nnums = {}\nnums.append({d})\nnums.pop(0)\nlast = nums.pop()\nprint(nums, last)\n```",
                    int_list(&vals)
                ),
                format!(
                    "It prints {} {}.",
                    int_list(&out),
                    popped
                ),
                Some(format!(
                    "After append and pop(0), the list is {}; pop() removes and returns {popped}, leaving {}.",
                    int_list(&{
                        let mut t = vals.clone();
                        t.push(d);
                        t.remove(0);
                        t
                    }),
                    int_list(&out)
                )),
            ))
        }
        7 => {
            let n0 = rr(rng, 5, 250);
            let mut n = n0;
            let mut count = 0;
            while n > 1 {
                n /= 2;
                count += 1;
            }
            Some(qa(
                "python_while_loop_trace",
                "medium",
                format!(
                    "What does this Python code print?\n\n```python\nn = {n0}\ncount = 0\nwhile n > 1:\n    n = n // 2\n    count += 1\nprint(count)\n```"
                ),
                format!("It prints {count}."),
                Some(format!(
                    "Repeated floor division of {n0} by 2 reaches 1 after {count} iterations."
                )),
            ))
        }
        8 => {
            let n = rr(rng, 0, 40);
            let k = rr(rng, 2, 15);
            let out = if n > k { n - k } else { n + k };
            Some(qa(
                "python_function_branch",
                "easy",
                format!(
                    "What does this Python code print?\n\n```python\ndef adjust(n, k):\n    if n > k:\n        return n - k\n    return n + k\n\nprint(adjust({n}, {k}))\n```"
                ),
                format!("It prints {out}."),
                Some(format!(
                    "Since {n} is {} {k}, adjust executes the {} branch and returns {out}.",
                    if n > k { "greater than" } else { "not greater than" },
                    if n > k { "subtraction" } else { "addition" }
                )),
            ))
        }
        9 => {
            let a = rr(rng, 2, 7);
            let b = rr(rng, 2, 7);
            let mut count = 0;
            for i in 0..a {
                for j in 0..b {
                    if (i + j) % 2 == 0 {
                        count += 1;
                    }
                }
            }
            Some(qa(
                "python_nested_loop_trace",
                "hard",
                format!(
                    "What does this Python code print?\n\n```python\ncount = 0\nfor i in range({a}):\n    for j in range({b}):\n        if (i + j) % 2 == 0:\n            count += 1\nprint(count)\n```"
                ),
                format!("It prints {count}."),
                Some(format!(
                    "The nested loop visits {a} * {b} = {} pairs (i, j); exactly {count} have (i + j) even.",
                    a * b
                )),
            ))
        }
        10 => {
            let n = rr(rng, 3, 20);
            let ans = n * (n + 1) * (2 * n + 1) / 6;
            Some(qa(
                "python_code_writing",
                "medium",
                format!(
                    "Write a Python function sum_squares(n) that returns the sum of the squares of the integers from 1 through n inclusive. Then show what it returns for n = {n}."
                ),
                format!(
                    "```python\ndef sum_squares(n):\n    return sum(i * i for i in range(1, n + 1))\n```\nFor n = {n}, `sum_squares({n})` returns {ans}."
                ),
                Some(format!(
                    "The formula n(n + 1)(2n + 1)/6 gives {n} * {} * {} / 6 = {ans}.",
                    n + 1,
                    2 * n + 1
                )),
            ))
        }
        11 => {
            let vals: Vec<i64> = (0..5).map(|_| rr(rng, -9, 25)).collect();
            let evens: Vec<i64> = vals.iter().copied().filter(|x| x % 2 == 0).collect();
            Some(qa(
                "python_code_writing",
                "medium",
                format!(
                    "Write a Python function evens(values) that returns a new list containing only the even integers from values, preserving their order. Show the result for {}.",
                    int_list(&vals)
                ),
                format!(
                    "```python\ndef evens(values):\n    return [v for v in values if v % 2 == 0]\n```\n`evens({})` returns {}.",
                    int_list(&vals),
                    int_list(&evens)
                ),
                Some(format!(
                    "Testing each value's remainder modulo 2 keeps the even ones: {}.",
                    int_list(&evens)
                )),
            ))
        }
        12 => {
            let n = rr(rng, 3, 35);
            let wrong: i64 = (1..n).sum();
            let right: i64 = (1..=n).sum();
            Some(qa(
                "python_debug_off_by_one",
                "medium",
                format!(
                    "This Python code is supposed to compute the sum 1 + 2 + ... + n, but it is wrong for n = {n}:\n\n```python\nn = {n}\ntotal = 0\nfor i in range(1, n):\n    total += i\nprint(total)\n```\nIdentify the bug, show the fixed loop, and state the correct output for n = {n}."
                ),
                format!(
                    "The bug is that range(1, n) stops at n - 1. Use range(1, n + 1) so n is included:\n\n```python\nn = {n}\ntotal = 0\nfor i in range(1, n + 1):\n    total += i\nprint(total)\n```\nFor n = {n}, the output is {right} (the buggy code prints {wrong})."
                ),
                Some(format!(
                    "The upper bound of range is exclusive, so range(1, n) gives 1..={}. The fixed range includes {n}; the sum is {right}.",
                    n - 1
                )),
            ))
        }
        13 => {
            let n = rr(rng, 3, 35);
            let right: i64 = (1..=n).sum();
            Some(qa(
                "python_debug_accumulator",
                "medium",
                format!(
                    "This Python code should sum the integers from 1 through {n}, but it returns the wrong answer:\n\n```python\ntotal = 0\nfor i in range(1, {n} + 1):\n    total = i\nprint(total)\n```\nExplain the bug, give the corrected line, and state the correct result."
                ),
                format!(
                    "The line `total = i` overwrites the accumulator on every iteration. Replace it with `total += i`:\n\n```python\ntotal = 0\nfor i in range(1, {n} + 1):\n    total += i\nprint(total)\n```\nThe corrected code prints {right}."
                ),
                Some(format!(
                    "Repeated assignment keeps only {n}; accumulation computes 1 + 2 + ... + {n} = {right}."
                )),
            ))
        }
        14 => {
            let len = rr(rng, 5, 8) as usize;
            let vals: Vec<i64> = (0..len).map(|_| rr(rng, 0, 30)).collect();
            let start = rr(rng, 0, len as i64 - 4) as usize;
            let end = start + rr(rng, 1, (len - start - 2).max(1) as i64) as usize;
            let end = end.min(vals.len() - 1);
            let intended: Vec<i64> = vals[start..=end].to_vec();
            Some(qa(
                "python_debug_slice",
                "hard",
                format!(
                    "This Python code should print the elements from index {start} through index {end} inclusive, but it misses the last one:\n\n```python\nvals = {}\nprint(vals[{start}:{end}])\n```\nExplain the slice boundary bug, give the fixed slice, and show the correct output.",
                    int_list(&vals)
                ),
                format!(
                    "Python slice end indices are exclusive, so `vals[{start}:{end}]` omits index {end}. Use `vals[{start}:{}]`:\n\n```python\nvals = {}\nprint(vals[{start}:{}])\n```\nThis prints {}.",
                    end + 1,
                    int_list(&vals),
                    end + 1,
                    int_list(&intended)
                ),
                Some(format!(
                    "Increment the exclusive end index from {end} to {} to include index {end}; the selected elements are {}.",
                    end + 1,
                    int_list(&intended)
                )),
            ))
        }
        15 => {
            let vals: Vec<i64> = (0..4).map(|_| rr(rng, 1, 15)).collect();
            let doubles: Vec<i64> = vals.iter().map(|x| x * 2).collect();
            let threshold = rr(rng, 4, 16);
            let filtered: Vec<i64> = doubles.iter().copied().filter(|x| *x > threshold).collect();
            Some(multi(
                "python_multi_turn_code",
                "medium",
                vec![
                    user(format!(
                        "Write a Python function double_all(nums) that returns each number in nums doubled. Show its result for {}.",
                        int_list(&vals)
                    )),
                    assistant(format!(
                        "```python\ndef double_all(nums):\n    return [x * 2 for x in nums]\n```\nFor {}, it returns {}.",
                        int_list(&vals),
                        int_list(&doubles)
                    )),
                    user(format!(
                        "Now make it return only the doubled values greater than {threshold}. What does the modified function return for the same input?"
                    )),
                    assistant(format!(
                        "```python\ndef double_all(nums):\n    return [x * 2 for x in nums if x * 2 > {threshold}]\n```\nFor {}, it now returns {}.",
                        int_list(&vals),
                        int_list(&filtered)
                    )),
                ],
            ))
        }
        16 => {
            let words = ["red", "blue", "green", "mint", "gold", "gray"];
            let w1 = words[rng.gen_range(words.len())];
            let mut w2 = words[rng.gen_range(words.len())];
            if w1 == w2 {
                w2 = "teal";
            }
            let sep = if rng.gen_range(2) == 0 { "-" } else { "_" };
            let joined = format!("{w1}{sep}{w2}");
            let total_len = w1.len() + w2.len() + 1;
            Some(qa(
                "python_string_methods",
                "easy",
                format!(
                    "What does this Python code print?\n\n```python\na = \"{w1}\"\nb = \"{w2}\"\nprint((a + \"{sep}\" + b).upper(), len(a + b) + 1, \"{w1}\".count(\"{}\"))\n```",
                    w1.chars().next().unwrap_or('a')
                ),
                format!(
                    "It prints {} {total_len} {}.",
                    joined.to_uppercase(),
                    w1.matches(w1.chars().next().unwrap_or('a')).count()
                ),
                Some(format!(
                    "Concatenating with the separator produces \"{joined}\", upper() gives {}; the total length with one separator is {total_len}; count reports matching characters.",
                    joined.to_uppercase()
                )),
            ))
        }
        17 => {
            let a = rr(rng, -10, 20);
            let b = rr(rng, -10, 20);
            let first = a > b && a % 2 == 0;
            let second = a < b || b % 3 == 0;
            Some(qa(
                "python_boolean_trace",
                "medium",
                format!(
                    "What does this Python code print?\n\n```python\na = {a}\nb = {b}\nprint(a > b and a % 2 == 0, a < b or b % 3 == 0)\n```"
                ),
                format!(
                    "It prints {} {}.",
                    if first { "True" } else { "False" },
                    if second { "True" } else { "False" }
                ),
                Some(format!(
                    "a > b is {}, a % 2 == 0 is {}, so the and expression is {}; a < b is {}, b % 3 == 0 is {}, so the or expression is {}.",
                    a > b,
                    a % 2 == 0,
                    first,
                    a < b,
                    b % 3 == 0,
                    second
                )),
            ))
        }
        18 => {
            let vals: Vec<i64> = (0..6).map(|_| rr(rng, -20, 40)).collect();
            let sorted = {
                let mut s = vals.clone();
                s.sort();
                s
            };
            let names = pick_names(rng, 1);
            Some(qa(
                "python_sort_trace",
                "easy",
                format!(
                    "{} runs this Python code. What does it print?\n\n```python\nvals = {}\nvals.sort()\nprint(vals[0], vals[-1])\n```",
                    names[0],
                    int_list(&vals)
                ),
                format!(
                    "It prints {} {}.",
                    sorted.first().copied().unwrap_or(0),
                    sorted.last().copied().unwrap_or(0)
                ),
                Some(format!(
                    "sort() orders the values ascending to {}; the first and last elements are {} and {}.",
                    int_list(&sorted),
                    sorted.first().copied().unwrap_or(0),
                    sorted.last().copied().unwrap_or(0)
                )),
            ))
        }
        _ => None,
    }
}
