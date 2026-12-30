//! Built-in executable SWE benchmark tasks.
//!
//! Every task gives the model a realistic issue/repair prompt, extracts code
//! from its reply, compiles/runs it with hidden tests, and requires a runtime
//! pass marker. Reference solutions are used only by `0z swe-bench --self-test`
//! to validate the harness itself.

use super::swebench::{Lang, Task};

macro_rules! task {
    ($id:literal, $lang:ident, $cat:literal, $prompt:literal, $solution:literal, $test:literal) => {
        Task {
            id: $id,
            lang: Lang::$lang,
            category: $cat,
            prompt: $prompt,
            solution: $solution,
            test: $test,
        }
    };
}

pub const TASKS: &[Task] = &[
    // =====================================================================
    // Rust (16)
    // =====================================================================
    task!(
        "rust_add_fix",
        Rust,
        "bugfix",
        "Fix this Rust function: fn add(a: i32, b: i32) -> i32 { a - b }",
        "fn add(a: i32, b: i32) -> i32 { a + b }",
        r#"
assert_eq!(add(2, 3), 5);
assert_eq!(add(-1, 1), 0);
assert_eq!(add(10, -4), 6);
"#
    ),
    task!(
        "rust_sub_fix",
        Rust,
        "bugfix",
        "Fix this bug: fn sub(a: i32, b: i32) -> i32 { a + b }",
        "fn sub(a: i32, b: i32) -> i32 { a - b }",
        r#"
assert_eq!(sub(5, 2), 3);
assert_eq!(sub(0, 7), -7);
assert_eq!(sub(-3, -2), -1);
"#
    ),
    task!(
        "rust_sum_to_fix",
        Rust,
        "bugfix",
        "Fix the bug: fn sum_to(n: u32) -> u32 { (1..n).sum() }",
        "fn sum_to(n: u32) -> u32 { (1..=n).sum() }",
        r#"
assert_eq!(sum_to(1), 1);
assert_eq!(sum_to(5), 15);
assert_eq!(sum_to(10), 55);
"#
    ),
    task!(
        "rust_even_fix",
        Rust,
        "bugfix",
        "Fix the bug: fn is_even(n: i32) -> bool { n % 2 == 1 }",
        "fn is_even(n: i32) -> bool { n % 2 == 0 }",
        r#"
assert!(is_even(2));
assert!(!is_even(3));
assert!(is_even(0));
assert!(is_even(-4));
"#
    ),
    task!(
        "rust_max_fix",
        Rust,
        "bugfix",
        "Fix the bug: fn max2(a: i32, b: i32) -> i32 { if a < b { a } else { b } }",
        "fn max2(a: i32, b: i32) -> i32 { if a > b { a } else { b } }",
        r#"
assert_eq!(max2(2, 5), 5);
assert_eq!(max2(-1, -5), -1);
assert_eq!(max2(3, 3), 3);
"#
    ),
    task!(
        "rust_factorial_fix",
        Rust,
        "bugfix",
        "Fix the bug: fn factorial(n: u64) -> u64 { (1..n).product() }",
        "fn factorial(n: u64) -> u64 { (1..=n).product() }",
        r#"
assert_eq!(factorial(0), 1);
assert_eq!(factorial(1), 1);
assert_eq!(factorial(5), 120);
"#
    ),
    task!(
        "rust_clamp_fix",
        Rust,
        "edge-case",
        "Fix the bug: fn clamp(x: i32, lo: i32, hi: i32) -> i32 { if x < lo { hi } else if x > hi { lo } else { x } }",
        "fn clamp(x: i32, lo: i32, hi: i32) -> i32 { if x < lo { lo } else if x > hi { hi } else { x } }",
        r#"
assert_eq!(clamp(5, 0, 10), 5);
assert_eq!(clamp(-1, 0, 10), 0);
assert_eq!(clamp(20, 0, 10), 10);
assert_eq!(clamp(0, 0, 10), 0);
assert_eq!(clamp(10, 0, 10), 10);
"#
    ),
    task!(
        "rust_abs_fix",
        Rust,
        "bugfix",
        "Fix the bug: fn abs_val(x: i32) -> i32 { if x < 0 { x } else { -x } }",
        "fn abs_val(x: i32) -> i32 { if x < 0 { -x } else { x } }",
        r#"
assert_eq!(abs_val(-3), 3);
assert_eq!(abs_val(4), 4);
assert_eq!(abs_val(0), 0);
"#
    ),
    task!(
        "rust_square_fix",
        Rust,
        "bugfix",
        "Fix the bug in Rust: fn square(x: i32) -> i32 { x + x }",
        "fn square(x: i32) -> i32 { x * x }",
        r#"
assert_eq!(square(3), 9);
assert_eq!(square(-2), 4);
assert_eq!(square(0), 0);
"#
    ),
    task!(
        "rust_reverse_fix",
        Rust,
        "bugfix",
        "Fix the bug: fn reverse(s: &str) -> String { s.to_string() }",
        "fn reverse(s: &str) -> String { s.chars().rev().collect() }",
        r#"
assert_eq!(reverse("abc"), "cba");
assert_eq!(reverse(""), "");
assert_eq!(reverse("abba"), "abba");
"#
    ),
    task!(
        "rust_sum_slice_fix",
        Rust,
        "bugfix",
        "Fix the bug: fn sum(xs: &[i32]) -> i32 { xs.iter().product() }",
        "fn sum(xs: &[i32]) -> i32 { xs.iter().sum() }",
        r#"
assert_eq!(sum(&[1, 2, 3]), 6);
assert_eq!(sum(&[]), 0);
assert_eq!(sum(&[-1, 1]), 0);
"#
    ),
    task!(
        "rust_min_val",
        Rust,
        "algorithm",
        "Write a Rust function min_val(xs: &[i32]) -> i32 that returns the minimum of a non-empty slice.",
        "fn min_val(xs: &[i32]) -> i32 { *xs.iter().min().unwrap() }",
        r#"
assert_eq!(min_val(&[3, 1, 2]), 1);
assert_eq!(min_val(&[-5, -2]), -5);
assert_eq!(min_val(&[7]), 7);
"#
    ),
    task!(
        "rust_count_vowels",
        Rust,
        "algorithm",
        "Write a Rust function count_vowels(s: &str) -> usize that counts case-insensitive a e i o u.",
        r#"fn count_vowels(s: &str) -> usize {
    s.chars().filter(|c| "aeiouAEIOU".contains(*c)).count()
}"#,
        r#"
assert_eq!(count_vowels("hello"), 2);
assert_eq!(count_vowels("AEIOU"), 5);
assert_eq!(count_vowels(""), 0);
assert_eq!(count_vowels("sky"), 0);
"#
    ),
    task!(
        "rust_fib_fix",
        Rust,
        "bugfix",
        "Fix the bug: fn fib(n: u32) -> u64 { if n < 2 { 1 } else { fib(n - 1) + fib(n - 2) } }",
        r#"fn fib(n: u32) -> u64 {
    if n < 2 { n as u64 } else { fib(n - 1) + fib(n - 2) }
}"#,
        r#"
assert_eq!(fib(0), 0);
assert_eq!(fib(1), 1);
assert_eq!(fib(7), 13);
"#
    ),
    task!(
        "rust_is_palindrome",
        Rust,
        "algorithm",
        "Write a Rust function is_palindrome(s: &str) -> bool.",
        r#"fn is_palindrome(s: &str) -> bool {
    let c: Vec<char> = s.chars().collect();
    let r: Vec<char> = c.iter().rev().cloned().collect();
    c == r
}"#,
        r#"
assert!(is_palindrome("aba"));
assert!(!is_palindrome("abc"));
assert!(is_palindrome(""));
assert!(is_palindrome("abba"));
"#
    ),
    task!(
        "rust_power_fix",
        Rust,
        "bugfix",
        "Fix this Rust function: fn power(base: i32, exp: u32) -> i32 { base * exp as i32 }",
        "fn power(base: i32, exp: u32) -> i32 { base.pow(exp) }",
        r#"
assert_eq!(power(2, 3), 8);
assert_eq!(power(5, 0), 1);
assert_eq!(power(-2, 3), -8);
assert_eq!(power(3, 4), 81);
"#
    ),

    // =====================================================================
    // Python (16)
    // =====================================================================
    task!(
        "py_add_fix",
        Python,
        "bugfix",
        "Fix this Python function: def add(a, b): return a - b",
        "def add(a, b): return a + b",
        r#"
assert add(2, 3) == 5
assert add(-1, 1) == 0
assert add(10, -4) == 6
"#
    ),
    task!(
        "py_sub_fix",
        Python,
        "bugfix",
        "Fix this Python function: def sub(a, b): return a + b",
        "def sub(a, b): return a - b",
        r#"
assert sub(5, 2) == 3
assert sub(0, 7) == -7
assert sub(-3, -2) == -1
"#
    ),
    task!(
        "py_even_fix",
        Python,
        "bugfix",
        "Fix the bug in Python: def is_even(n): return n % 2 == 1",
        "def is_even(n): return n % 2 == 0",
        r#"
assert is_even(2) is True
assert is_even(3) is False
assert is_even(0) is True
assert is_even(-4) is True
"#
    ),
    task!(
        "py_div_guard",
        Python,
        "edge-case",
        "Add a zero-division guard to: def div(a, b): return a / b",
        r#"def div(a, b):
    if b == 0:
        return None
    return a / b"#,
        r#"
assert div(6, 3) == 2
assert div(1, 0) is None
assert div(0, 5) == 0
"#
    ),
    task!(
        "py_max2_fix",
        Python,
        "bugfix",
        "Fix the bug in Python: def max2(a, b): return a if a < b else b",
        "def max2(a, b): return a if a > b else b",
        r#"
assert max2(2, 5) == 5
assert max2(-1, -5) == -1
assert max2(3, 3) == 3
"#
    ),
    task!(
        "py_factorial_fix",
        Python,
        "bugfix",
        "Fix the bug: def factorial(n): return 0 if n == 0 else n * factorial(n - 1)",
        r#"def factorial(n):
    if n == 0:
        return 1
    return n * factorial(n - 1)"#,
        r#"
assert factorial(0) == 1
assert factorial(1) == 1
assert factorial(5) == 120
"#
    ),
    task!(
        "py_abs_fix",
        Python,
        "bugfix",
        "Fix the bug: def abs_val(x): return -x if x > 0 else x",
        "def abs_val(x): return -x if x < 0 else x",
        r#"
assert abs_val(-3) == 3
assert abs_val(4) == 4
assert abs_val(0) == 0
"#
    ),
    task!(
        "py_total_fix",
        Python,
        "bugfix",
        "Fix the bug: def total(xs): return 0 if not xs else xs[0]",
        "def total(xs): return sum(xs)",
        r#"
assert total([1, 2, 3]) == 6
assert total([]) == 0
assert total([-2, 5]) == 3
"#
    ),
    task!(
        "py_vowels_fix",
        Python,
        "bugfix",
        r#"Fix the bug: def count_vowels(s): return sum(1 for c in s if c in "aeiou") must be case-insensitive."#,
        r#"def count_vowels(s):
    return sum(1 for c in s.lower() if c in "aeiou")"#,
        r#"
assert count_vowels("Hello") == 2
assert count_vowels("AEIOU") == 5
assert count_vowels("") == 0
assert count_vowels("sky") == 0
"#
    ),
    task!(
        "py_reverse_fix",
        Python,
        "bugfix",
        "Fix the bug: def reverse(s): return s",
        "def reverse(s): return s[::-1]",
        r#"
assert reverse("abc") == "cba"
assert reverse("") == ""
assert reverse("abba") == "abba"
"#
    ),
    task!(
        "py_string_len_fix",
        Python,
        "bugfix",
        "Fix the bug: def string_len(s): return len(s) - 1",
        "def string_len(s): return len(s)",
        r#"
assert string_len("abc") == 3
assert string_len("") == 0
assert string_len("a") == 1
"#
    ),
    task!(
        "py_average_fix",
        Python,
        "bugfix",
        "Fix the bug: def average(xs): return sum(xs) / (len(xs) - 1) if xs else 0",
        "def average(xs): return sum(xs) / len(xs) if xs else 0",
        r#"
assert average([1, 2, 3]) == 2
assert average([5]) == 5
assert average([]) == 0
"#
    ),
    task!(
        "py_clamp_feature",
        Python,
        "feature",
        "Write a Python function clamp(x, lo, hi) that clamps x to [lo, hi].",
        "def clamp(x, lo, hi): return max(lo, min(x, hi))",
        r#"
assert clamp(5, 0, 10) == 5
assert clamp(-1, 0, 10) == 0
assert clamp(20, 0, 10) == 10
assert clamp(0, 0, 10) == 0
"#
    ),
    task!(
        "py_is_palindrome",
        Python,
        "algorithm",
        "Write a Python function is_palindrome(s) that returns a bool.",
        "def is_palindrome(s): return s == s[::-1]",
        r#"
assert is_palindrome("aba") is True
assert is_palindrome("abc") is False
assert is_palindrome("") is True
assert is_palindrome("abba") is True
"#
    ),
    task!(
        "py_power_fix",
        Python,
        "bugfix",
        "Fix the bug: def power(base, exp): return base * exp",
        "def power(base, exp): return base ** exp",
        r#"
assert power(2, 3) == 8
assert power(5, 0) == 1
assert power(-2, 3) == -8
"#
    ),
    task!(
        "py_sum_even",
        Python,
        "algorithm",
        "Write a Python function sum_even(xs) that sums the even numbers in xs.",
        "def sum_even(xs): return sum(x for x in xs if x % 2 == 0)",
        r#"
assert sum_even([1, 2, 4, 5]) == 6
assert sum_even([]) == 0
assert sum_even([3, 7]) == 0
assert sum_even([-2, 3]) == -2
"#
    ),

    // =====================================================================
    // JavaScript (16)
    // =====================================================================
    task!(
        "js_add_fix",
        JavaScript,
        "bugfix",
        "Fix the bug in JavaScript: function add(a, b) { return a - b; }",
        "function add(a, b) { return a + b; }",
        r#"
__assert.strictEqual(add(2, 3), 5);
__assert.strictEqual(add(-1, 1), 0);
__assert.strictEqual(add(10, -4), 6);
"#
    ),
    task!(
        "js_max_fix",
        JavaScript,
        "bugfix",
        "Fix this bug in JavaScript: function max(a, b) { return a < b ? a : b; }",
        "function max(a, b) { return a > b ? a : b; }",
        r#"
__assert.strictEqual(max(2, 5), 5);
__assert.strictEqual(max(-1, -5), -1);
__assert.strictEqual(max(3, 3), 3);
"#
    ),
    task!(
        "js_even_fix",
        JavaScript,
        "bugfix",
        "Fix the bug in JavaScript: function isEven(n) { return n % 2 === 1; }",
        "function isEven(n) { return n % 2 === 0; }",
        r#"
__assert.strictEqual(isEven(2), true);
__assert.strictEqual(isEven(3), false);
__assert.strictEqual(isEven(0), true);
__assert.strictEqual(isEven(-4), true);
"#
    ),
    task!(
        "js_sub_fix",
        JavaScript,
        "bugfix",
        "Fix the bug in JavaScript: function sub(a, b) { return a + b; }",
        "function sub(a, b) { return a - b; }",
        r#"
__assert.strictEqual(sub(5, 2), 3);
__assert.strictEqual(sub(0, 7), -7);
__assert.strictEqual(sub(-3, -2), -1);
"#
    ),
    task!(
        "js_mul_fix",
        JavaScript,
        "bugfix",
        "Fix the bug in JavaScript: function mul(a, b) { return a + b; }",
        "function mul(a, b) { return a * b; }",
        r#"
__assert.strictEqual(mul(3, 4), 12);
__assert.strictEqual(mul(-2, 5), -10);
__assert.strictEqual(mul(0, 9), 0);
"#
    ),
    task!(
        "js_factorial_fix",
        JavaScript,
        "bugfix",
        "Fix the bug: function factorial(n) { let r = 0; for (let i = 2; i <= n; i++) r *= i; return r; }",
        r#"function factorial(n) {
  let r = 1;
  for (let i = 2; i <= n; i++) r *= i;
  return r;
}"#,
        r#"
__assert.strictEqual(factorial(0), 1);
__assert.strictEqual(factorial(1), 1);
__assert.strictEqual(factorial(5), 120);
"#
    ),
    task!(
        "js_reverse_fix",
        JavaScript,
        "bugfix",
        "Fix the bug: function reverse(s) { return s; }",
        "function reverse(s) { return s.split('').reverse().join(''); }",
        r#"
__assert.strictEqual(reverse("abc"), "cba");
__assert.strictEqual(reverse(""), "");
__assert.strictEqual(reverse("abba"), "abba");
"#
    ),
    task!(
        "js_sum_fix",
        JavaScript,
        "bugfix",
        "Fix the bug: function sum(xs) { return xs.reduce((a, b) => a + b, 1); }",
        "function sum(xs) { return xs.reduce((a, b) => a + b, 0); }",
        r#"
__assert.strictEqual(sum([1, 2, 3]), 6);
__assert.strictEqual(sum([]), 0);
__assert.strictEqual(sum([5]), 5);
"#
    ),
    task!(
        "js_abs_fix",
        JavaScript,
        "bugfix",
        "Fix the bug: function absVal(x) { return x < 0 ? x : -x; }",
        "function absVal(x) { return x < 0 ? -x : x; }",
        r#"
__assert.strictEqual(absVal(-3), 3);
__assert.strictEqual(absVal(4), 4);
__assert.strictEqual(absVal(0), 0);
"#
    ),
    task!(
        "js_vowels_fix",
        JavaScript,
        "bugfix",
        "Fix the bug: function countVowels(s) { return s.length; } should count case-insensitive vowels.",
        "function countVowels(s) { return (s.match(/[aeiou]/gi) || []).length; }",
        r#"
__assert.strictEqual(countVowels("Hello"), 2);
__assert.strictEqual(countVowels("AEIOU"), 5);
__assert.strictEqual(countVowels(""), 0);
__assert.strictEqual(countVowels("sky"), 0);
"#
    ),
    task!(
        "js_string_len_fix",
        JavaScript,
        "bugfix",
        "Fix the bug: function stringLen(s) { return s.length - 1; }",
        "function stringLen(s) { return s.length; }",
        r#"
__assert.strictEqual(stringLen("abc"), 3);
__assert.strictEqual(stringLen(""), 0);
__assert.strictEqual(stringLen("a"), 1);
"#
    ),
    task!(
        "js_average_fix",
        JavaScript,
        "bugfix",
        "Fix the bug: function average(xs) { if (xs.length === 0) return 0; return xs.reduce((a, b) => a + b, 0) / (xs.length - 1); }",
        r#"function average(xs) {
  if (xs.length === 0) return 0;
  return xs.reduce((a, b) => a + b, 0) / xs.length;
}"#,
        r#"
__assert.strictEqual(average([1, 2, 3]), 2);
__assert.strictEqual(average([5]), 5);
__assert.strictEqual(average([]), 0);
"#
    ),
    task!(
        "js_is_palindrome",
        JavaScript,
        "algorithm",
        "Write a JavaScript function isPalindrome(s) that returns a boolean.",
        "function isPalindrome(s) { return s === s.split('').reverse().join(''); }",
        r#"
__assert.strictEqual(isPalindrome("aba"), true);
__assert.strictEqual(isPalindrome("abc"), false);
__assert.strictEqual(isPalindrome(""), true);
__assert.strictEqual(isPalindrome("abba"), true);
"#
    ),
    task!(
        "js_power_fix",
        JavaScript,
        "bugfix",
        "Fix the bug: function power(base, exp) { return base * exp; }",
        "function power(base, exp) { return base ** exp; }",
        r#"
__assert.strictEqual(power(2, 3), 8);
__assert.strictEqual(power(5, 0), 1);
__assert.strictEqual(power(-2, 3), -8);
"#
    ),
    task!(
        "js_square_fix",
        JavaScript,
        "bugfix",
        "Fix the bug: function square(x) { return x + x; }",
        "function square(x) { return x * x; }",
        r#"
__assert.strictEqual(square(3), 9);
__assert.strictEqual(square(-2), 4);
__assert.strictEqual(square(0), 0);
"#
    ),
    task!(
        "js_min_val",
        JavaScript,
        "algorithm",
        "Write a JavaScript function minVal(xs) that returns the minimum of a non-empty array.",
        "function minVal(xs) { return Math.min(...xs); }",
        r#"
__assert.strictEqual(minVal([3, 1, 2]), 1);
__assert.strictEqual(minVal([-5, -2]), -5);
__assert.strictEqual(minVal([7]), 7);
"#
    ),

    // =====================================================================
    // C (8)
    // =====================================================================
    task!(
        "c_add_fix",
        C,
        "bugfix",
        "Fix this C function: int add(int a, int b) { return a - b; }",
        "int add(int a, int b) { return a + b; }",
        r#"
assert(add(2, 3) == 5);
assert(add(-1, 1) == 0);
assert(add(10, -4) == 6);
"#
    ),
    task!(
        "c_sub_fix",
        C,
        "bugfix",
        "Fix this C function: int sub(int a, int b) { return a + b; }",
        "int sub(int a, int b) { return a - b; }",
        r#"
assert(sub(5, 2) == 3);
assert(sub(0, 7) == -7);
assert(sub(-3, -2) == -1);
"#
    ),
    task!(
        "c_even_fix",
        C,
        "bugfix",
        "Fix the bug: int is_even(int n) { return n % 2 == 1; }",
        "int is_even(int n) { return n % 2 == 0; }",
        r#"
assert(is_even(2) == 1);
assert(is_even(3) == 0);
assert(is_even(0) == 1);
assert(is_even(-4) == 1);
"#
    ),
    task!(
        "c_max_fix",
        C,
        "bugfix",
        "Fix the bug: int max2(int a, int b) { return a < b ? a : b; }",
        "int max2(int a, int b) { return a > b ? a : b; }",
        r#"
assert(max2(2, 5) == 5);
assert(max2(-1, -5) == -1);
assert(max2(3, 3) == 3);
"#
    ),
    task!(
        "c_square_fix",
        C,
        "bugfix",
        "Fix the bug: int square(int x) { return x + x; }",
        "int square(int x) { return x * x; }",
        r#"
assert(square(3) == 9);
assert(square(-2) == 4);
assert(square(0) == 0);
"#
    ),
    task!(
        "c_sum_to_fix",
        C,
        "bugfix",
        "Fix the bug: int sum_to(int n) { int s = 0; for (int i = 1; i < n; i++) s += i; return s; }",
        r#"int sum_to(int n) {
  int s = 0;
  for (int i = 1; i <= n; i++) s += i;
  return s;
}"#,
        r#"
assert(sum_to(1) == 1);
assert(sum_to(5) == 15);
assert(sum_to(10) == 55);
"#
    ),
    task!(
        "c_abs_fix",
        C,
        "bugfix",
        "Fix the bug: int abs_val(int x) { return x < 0 ? x : -x; }",
        "int abs_val(int x) { return x < 0 ? -x : x; }",
        r#"
assert(abs_val(-3) == 3);
assert(abs_val(4) == 4);
assert(abs_val(0) == 0);
"#
    ),
    task!(
        "c_power_fix",
        C,
        "bugfix",
        "Fix this C function: int power(int base, int exp) { return base * exp; }",
        r#"int power(int base, int exp) {
  int r = 1;
  for (int i = 0; i < exp; i++) r *= base;
  return r;
}"#,
        r#"
assert(power(2, 3) == 8);
assert(power(5, 0) == 1);
assert(power(-2, 3) == -8);
assert(power(3, 4) == 81);
"#
    ),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn task_ids_are_unique() {
        let mut ids: Vec<&str> = TASKS.iter().map(|t| t.id).collect();
        let n = ids.len();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), n);
        assert_eq!(n, 56);
    }
}
