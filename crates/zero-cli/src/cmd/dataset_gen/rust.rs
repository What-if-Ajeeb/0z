use zero_core::Rng;

use super::{ascii_word, assistant, int_list, multi, pick_names, qa, rr, user, Content};

pub(super) const FAMILIES: usize = 19;

fn debug_i64s(vals: &[i64]) -> String {
    format!("{vals:?}")
}

pub(super) fn variant(variant: usize, rng: &mut Rng) -> Option<Content> {
    match variant % FAMILIES {
        0 => {
            let n = rr(rng, 3, 40);
            let ans = n * (n + 1) / 2;
            Some(qa(
                "rust_loop_trace",
                "medium",
                format!(
                    "What does this Rust code print?\n\n```rust\nfn main() {{\n    let mut total: i32 = 0;\n    for i in 1..={n} {{\n        total += i;\n    }}\n    println!(\"{{}}\", total);\n}}\n```"
                ),
                format!("It prints {ans}."),
                Some(format!(
                    "1..={n} is inclusive, so total = 1 + 2 + ... + {n} = {ans}."
                )),
            ))
        }
        1 => {
            let vals: Vec<i64> = (0..6).map(|_| rr(rng, -8, 25)).collect();
            let even_sum: i64 = vals.iter().filter(|&&x| x % 2 == 0).sum();
            Some(qa(
                "rust_iterator_trace",
                "medium",
                format!(
                    "What does this Rust code print?\n\n```rust\nfn main() {{\n    let nums = vec!{};\n    let total: i32 = nums.iter().filter(|&&x| x % 2 == 0).sum();\n    println!(\"{{}}\", total);\n}}\n```",
                    int_list(&vals)
                ),
                format!("It prints {even_sum}."),
                Some(format!(
                    "filter keeps the even elements of {}; their sum is {even_sum}.",
                    int_list(&vals)
                )),
            ))
        }
        2 => {
            let k = rr(rng, -5, 25);
            let a = rr(rng, 1, 20);
            let some = rng.gen_range(4) != 0;
            let result = if some { k + a } else { -1 };
            let value = if some {
                format!("Some({k})")
            } else {
                "None".to_string()
            };
            Some(qa(
                "rust_option_trace",
                "medium",
                format!(
                    "What does this Rust code print?\n\n```rust\nfn main() {{\n    let value: Option<i32> = {value};\n    let result = match value {{\n        Some(v) => v + {a},\n        None => -1,\n    }};\n    println!(\"{{}}\", result);\n}}\n```"
                ),
                format!("It prints {result}."),
                Some(if some {
                    format!("value is Some({k}), so the Some arm returns {k} + {a} = {result}.")
                } else {
                    "value is None, so the None arm returns -1.".to_string()
                }),
            ))
        }
        3 => {
            let word = ascii_word(rng);
            let len = word.len();
            let upper = word.to_uppercase();
            Some(qa(
                "rust_string_trace",
                "easy",
                format!(
                    "What does this Rust code print?\n\n```rust\nfn main() {{\n    let s = \"{word}\";\n    println!(\"{{}} {{}}\", s.len(), s.to_uppercase());\n}}\n```"
                ),
                format!("It prints {len} {upper}."),
                Some(format!(
                    "\"{word}\" has {len} ASCII bytes and uppercases to {upper}."
                )),
            ))
        }
        4 => {
            let a = rr(rng, 1, 30);
            let b = rr(rng, 1, 30);
            let c = rr(rng, 1, 30);
            let d = rr(rng, 1, 30);
            Some(qa(
                "rust_vec_trace",
                "hard",
                format!(
                    "What does this Rust code print?\n\n```rust\nfn main() {{\n    let mut v = vec![{a}, {b}, {c}];\n    v.push({d});\n    println!(\"{{}} {{}}\", v[0], v.len());\n}}\n```"
                ),
                format!("It prints {a} 4."),
                Some(format!(
                    "The vector has 3 elements initially; push adds {d}, so len is 4 and v[0] is {a}."
                )),
            ))
        }
        5 => {
            let n = rr(rng, 0, 60);
            let sub = rr(rng, 5, 40);
            let ans = if n > sub { n - sub } else { 0 };
            Some(qa(
                "rust_explain",
                "medium",
                format!(
                    "Explain what this Rust code computes and state the printed value.\n\n```rust\nfn adjust(x: u8) -> u8 {{\n    x.saturating_sub({sub})\n}}\n\nfn main() {{\n    let value: u8 = {n};\n    println!(\"{{}}\", adjust(value));\n}}\n```"
                ),
                format!(
                    "adjust subtracts {sub} from a u8, clamping at 0 instead of underflowing. With x = {n}, the result is {ans}, so the code prints {ans}."
                ),
                Some(if n > sub {
                    format!("{n} - {sub} = {ans} without hitting the clamp.")
                } else {
                    format!("{n} is not greater than {sub}, so saturating_sub clamps to 0.")
                }),
            ))
        }
        6 => {
            let n = rr(rng, 4, 50);
            let ans = n * (n - 1) / 2;
            Some(qa(
                "rust_exclusive_range",
                "easy",
                format!(
                    "What does this Rust code print?\n\n```rust\nfn main() {{\n    let total: i32 = (1..{n}).sum();\n    println!(\"{{}}\", total);\n}}\n```"
                ),
                format!("It prints {ans}."),
                Some(format!(
                    "1..{n} is exclusive of {n}, so it sums 1 through {}: {ans}.",
                    n - 1
                )),
            ))
        }
        7 => {
            let vals: Vec<i64> = (0..5).map(|_| rr(rng, -6, 20)).collect();
            let k = rr(rng, 2, 5);
            let total: i64 = vals.iter().map(|x| x * k).sum();
            Some(qa(
                "rust_iterator_map_trace",
                "medium",
                format!(
                    "What does this Rust code print?\n\n```rust\nfn main() {{\n    let nums = vec!{};\n    let total: i32 = nums.iter().map(|x| x * {k}).sum();\n    println!(\"{{}}\", total);\n}}\n```",
                    int_list(&vals)
                ),
                format!("It prints {total}."),
                Some(format!(
                    "Each element of {} is multiplied by {k} and summed: {total}.",
                    int_list(&vals)
                )),
            ))
        }
        8 => {
            let vals: Vec<i64> = (0..6).map(|_| rr(rng, -10, 30)).collect();
            let k = rr(rng, -5, 20);
            let count = vals.iter().filter(|&&x| x > k).count();
            Some(qa(
                "rust_iterator_count_trace",
                "medium",
                format!(
                    "What does this Rust code print?\n\n```rust\nfn main() {{\n    let nums = vec!{};\n    let count = nums.iter().filter(|&&x| x > {k}).count();\n    println!(\"{{}}\", count);\n}}\n```",
                    int_list(&vals)
                ),
                format!("It prints {count}."),
                Some(format!(
                    "Exactly {count} elements of {} are greater than {k}.",
                    int_list(&vals)
                )),
            ))
        }
        9 => {
            let words = ["red", "blue", "moss", "fern", "pine", "gold", "mint"];
            let n = rr(rng, 3, 5) as usize;
            let mut picked = Vec::new();
            while picked.len() < n {
                let w = words[rng.gen_range(words.len())];
                if !picked.contains(&w) {
                    picked.push(w);
                }
            }
            let text = picked.join(" ");
            Some(qa(
                "rust_string_split_trace",
                "easy",
                format!(
                    "What does this Rust code print?\n\n```rust\nfn main() {{\n    let text = \"{text}\";\n    println!(\"{{}}\", text.split_whitespace().count());\n}}\n```"
                ),
                format!("It prints {n}."),
                Some(format!(
                    "split_whitespace splits the {n} words in \"{text}\", so count() returns {n}."
                )),
            ))
        }
        10 => {
            let word = ascii_word(rng);
            Some(qa(
                "rust_ownership_explain",
                "medium",
                format!(
                    "Explain why this Rust code compiles and state what it prints.\n\n```rust\nfn main() {{\n    let a = String::from(\"{word}\");\n    let b = a.clone();\n    println!(\"{{}} {{}}\", a, b);\n}}\n```"
                ),
                format!(
                    "String::from creates an owned String in a. Calling a.clone() allocates an independent copy in b, so both a and b remain valid and the code prints \"{word} {word}\"."
                ),
                Some(
                    "Without clone(), assigning a to b would move ownership and make a unusable; clone keeps two independent owned strings."
                        .to_string(),
                ),
            ))
        }
        11 => {
            let k = rr(rng, -8, 25);
            let a = rr(rng, 2, 8);
            let ok = rng.gen_range(3) != 0;
            let result = if ok { k * a } else { -1 };
            let variant = if ok {
                format!("Ok({k})")
            } else {
                "Err(\"bad\")".to_string()
            };
            Some(qa(
                "rust_result_trace",
                "medium",
                format!(
                    "What does this Rust code print?\n\n```rust\nfn main() {{\n    let result: Result<i32, &str> = {variant};\n    let value = match result {{\n        Ok(v) => v * {a},\n        Err(_) => -1,\n    }};\n    println!(\"{{}}\", value);\n}}\n```"
                ),
                format!("It prints {result}."),
                Some(if ok {
                    format!("result is Ok({k}), so the Ok arm returns {k} * {a} = {result}.")
                } else {
                    "result is Err(\"bad\"), so the Err arm returns -1.".to_string()
                }),
            ))
        }
        12 => {
            let a = rr(rng, 1, 20);
            let b = rr(rng, 1, 20);
            let n = rr(rng, 1, 10);
            let final_value = a + n * b;
            Some(qa(
                "rust_struct_trace",
                "hard",
                format!(
                    "What does this Rust code print?\n\n```rust\nstruct Counter {{ value: i32 }}\nimpl Counter {{\n    fn add(&mut self, n: i32) {{\n        self.value += n;\n    }}\n}}\nfn main() {{\n    let mut c = Counter {{ value: {a} }};\n    for _ in 0..{n} {{\n        c.add({b});\n    }}\n    println!(\"{{}}\", c.value);\n}}\n```"
                ),
                format!("It prints {final_value}."),
                Some(format!(
                    "Starting from {a}, add({b}) is called {n} times: {a} + {n} * {b} = {final_value}."
                )),
            ))
        }
        13 => {
            let n = rr(rng, 4, 25);
            let buggy = n * (n - 1) / 2;
            let correct = n * (n + 1) / 2;
            Some(qa(
                "rust_debug_off_by_one",
                "medium",
                format!(
                    "This Rust code should sum 1 through {n} inclusive, but it gives the wrong result:\n\n```rust\nfn main() {{\n    let mut total: i32 = 0;\n    for i in 1..{n} {{\n        total += i;\n    }}\n    println!(\"{{}}\", total);\n}}\n```\nExplain the bug, show the fixed loop, and state the correct output."
                ),
                format!(
                    "The range 1..{n} excludes {n}. Use 1..={n} (or 1..{}):\n\n```rust\nfn main() {{\n    let mut total: i32 = 0;\n    for i in 1..={n} {{\n        total += i;\n    }}\n    println!(\"{{}}\", total);\n}}\n```\nThe buggy code prints {buggy}; the fixed code prints {correct}.",
                    n + 1
                ),
                Some(format!(
                    "An exclusive range stops one before its upper bound, omitting {n}; the inclusive sum is {correct}."
                )),
            ))
        }
        14 => {
            let a = rr(rng, 1, 20);
            let b = rr(rng, 1, 20);
            let c = rr(rng, 1, 20);
            Some(qa(
                "rust_debug_missing_mut",
                "easy",
                format!(
                    "This Rust code fails to compile:\n\n```rust\nfn main() {{\n    let v = vec![{a}, {b}];\n    v.push({c});\n    println!(\"{{:?}}\", v);\n}}\n```\nExplain the compiler error and give the minimal fix plus the output."
                ),
                format!(
                    "`push` mutates the Vec, so the binding must be mutable. Change `let v` to `let mut v`:\n\n```rust\nfn main() {{\n    let mut v = vec![{a}, {b}];\n    v.push({c});\n    println!(\"{{:?}}\", v);\n}}\n```\nThe fixed program prints {}.",
                    debug_i64s(&[a, b, c])
                ),
                Some(
                    "Method push takes &mut self, which requires a mutable binding; without mut the borrow checker rejects the call."
                        .to_string(),
                ),
            ))
        }
        15 => {
            let vals: Vec<i64> = (0..4).map(|_| rr(rng, 1, 12)).collect();
            let first: i64 = vals.iter().filter(|x| **x % 2 == 0).sum();
            let k = rr(rng, 2, 5);
            let second: i64 = vals.iter().filter(|x| **x % 2 == 0).map(|x| x * k).sum();
            Some(multi(
                "rust_multi_turn_code",
                "medium",
                vec![
                    user(format!(
                        "Write a Rust function sum_even(nums: &[i32]) -> i32 that sums the even values in nums. Show its result for &{}.",
                        int_list(&vals)
                    )),
                    assistant(format!(
                        "```rust\nfn sum_even(nums: &[i32]) -> i32 {{\n    nums.iter().filter(|x| **x % 2 == 0).sum()\n}}\n```\nCalling `sum_even(&{})` returns {first}.",
                        int_list(&vals)
                    )),
                    user(format!(
                        "Now change sum_even so each even value is multiplied by {k} before summing. What does it return for the same slice?"
                    )),
                    assistant(format!(
                        "```rust\nfn sum_even(nums: &[i32]) -> i32 {{\n    nums.iter().filter(|x| **x % 2 == 0).map(|x| x * {k}).sum()\n}}\n```\nFor &{}, it now returns {second}.",
                        int_list(&vals)
                    )),
                ],
            ))
        }
        16 => {
            let vals: Vec<i64> = (0..5).map(|_| rr(rng, -5, 20)).collect();
            let sorted = {
                let mut s = vals.clone();
                s.sort();
                s
            };
            let rev = {
                let mut s = sorted.clone();
                s.reverse();
                s
            };
            Some(qa(
                "rust_sort_reverse_trace",
                "medium",
                format!(
                    "What does this Rust code print?\n\n```rust\nfn main() {{\n    let mut nums = vec!{};\n    nums.sort();\n    nums.reverse();\n    println!(\"{{:?}}\", nums);\n}}\n```",
                    int_list(&vals)
                ),
                format!("It prints {}.", debug_i64s(&rev)),
                Some(format!(
                    "sort() gives {}; reverse() gives {}.",
                    debug_i64s(&sorted),
                    debug_i64s(&rev)
                )),
            ))
        }
        17 => {
            let vals: Vec<i64> = (0..6).map(|_| rr(rng, 1, 25)).collect();
            let total: i64 = vals[1..4].iter().sum();
            Some(qa(
                "rust_slice_trace",
                "medium",
                format!(
                    "What does this Rust code print?\n\n```rust\nfn main() {{\n    let nums = vec!{};\n    let total: i32 = nums[1..4].iter().sum();\n    println!(\"{{}}\", total);\n}}\n```",
                    int_list(&vals)
                ),
                format!("It prints {total}."),
                Some(format!(
                    "nums[1..4] contains the elements at indices 1, 2, and 3: {}, {} and {}; their sum is {total}.",
                    vals[1], vals[2], vals[3]
                )),
            ))
        }
        18 => {
            let word = ascii_word(rng);
            let suffix = if rng.gen_range(2) == 0 { "ify" } else { "er" };
            let mut combined = format!("{word}{suffix}");
            combined.push('!');
            let names = pick_names(rng, 1);
            let len = combined.len();
            Some(qa(
                "rust_string_push_trace",
                "easy",
                format!(
                    "{} runs this Rust code. What does it print?\n\n```rust\nfn main() {{\n    let mut s = String::from(\"{word}\");\n    s.push_str(\"{suffix}\");\n    s.push('!');\n    println!(\"{{}} {{}}\", s, s.len());\n}}\n```",
                    names[0]
                ),
                format!("It prints {combined} {len}."),
                Some(format!(
                    "push_str appends \"{suffix}\" and push appends '!', producing \"{combined}\" with length {len}."
                )),
            ))
        }
        _ => None,
    }
}
