use zero_core::Rng;

use super::{day_of_year, lcm, month_length, pick_names, qa, rr, Content};

pub(super) const FAMILIES: usize = 19;

const MONTH_NAMES: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

const DAYS: [&str; 7] = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
];

pub(super) fn variant(variant: usize, rng: &mut Rng) -> Option<Content> {
    match variant % FAMILIES {
        0 => {
            let names = pick_names(rng, 4);
            let ask_youngest = rng.gen_range(2) == 0;
            let answer = if ask_youngest { names[3] } else { names[0] };
            let which = if ask_youngest { "youngest" } else { "oldest" };
            Some(qa(
                "transitive_order",
                "easy",
                format!(
                    "{} is older than {}. {} is older than {}. {} is older than {}. Who is the {which}?",
                    names[0], names[1], names[1], names[2], names[2], names[3]
                ),
                answer,
                Some(format!(
                    "The age order is {} > {} > {} > {}, so {} is the {which}.",
                    names[0], names[1], names[2], names[3], answer
                )),
            ))
        }
        1 => {
            let start = rng.gen_range(7);
            let offset = rr(rng, 3, 90);
            let forward = rng.gen_range(2) == 0;
            let target = if forward {
                (start + offset as usize) % 7
            } else {
                (start + 7 - (offset as usize % 7)) % 7
            };
            let prompt = if forward {
                format!(
                    "If today is {}, what day of the week will it be in {offset} days?",
                    DAYS[start]
                )
            } else {
                format!(
                    "If today is {}, what day of the week was it {offset} days ago?",
                    DAYS[start]
                )
            };
            Some(qa(
                "day_of_week",
                "medium",
                prompt,
                DAYS[target],
                Some(format!(
                    "{offset} mod 7 = {}. Moving {} from {} gives {}.",
                    offset % 7,
                    if forward {
                        format!("{} days forward", offset % 7)
                    } else {
                        format!("{} days backward", offset % 7)
                    },
                    DAYS[start],
                    DAYS[target]
                )),
            ))
        }
        2 => {
            if rng.gen_range(2) == 0 {
                let n = rr(rng, 100, 99999);
                let even = n % 2 == 0;
                Some(qa(
                    "parity",
                    "easy",
                    format!("Is the integer {n} even or odd?"),
                    if even { "even" } else { "odd" },
                    Some(format!(
                        "The last digit is {}, which is {}, so {n} is {}.",
                        n % 10,
                        if even { "even" } else { "odd" },
                        if even { "even" } else { "odd" }
                    )),
                ))
            } else {
                let a = rr(rng, 10, 999);
                let b = rr(rng, 10, 999);
                let sum = a + b;
                let even = sum % 2 == 0;
                Some(qa(
                    "parity",
                    "easy",
                    format!("Is the sum {a} + {b} even or odd?"),
                    if even { "even" } else { "odd" },
                    Some(format!(
                        "{a} is {} and {b} is {}, so their sum {sum} is {}.",
                        if a % 2 == 0 { "even" } else { "odd" },
                        if b % 2 == 0 { "even" } else { "odd" },
                        if even { "even" } else { "odd" }
                    )),
                ))
            }
        }
        3 => {
            let names = pick_names(rng, 3);
            Some(qa(
                "logic_inference",
                "medium",
                format!(
                    "{} is taller than {}. {} is taller than {}. Which statement must be true?\n(1) {} is taller than {}\n(2) {} is taller than {}\n(3) {} and {} are the same height",
                    names[0], names[1], names[1], names[2], names[0], names[2], names[2], names[0], names[0], names[2]
                ),
                format!("(1) {} is taller than {}", names[0], names[2]),
                Some(format!(
                    "The ordering is {} > {} > {}. By transitivity {} > {}, so (1) follows.",
                    names[0], names[1], names[2], names[0], names[2]
                )),
            ))
        }
        4 => {
            let n = rr(rng, 1000, 999999);
            let sum: i64 = n.to_string().bytes().map(|b| (b - b'0') as i64).sum();
            let product: i64 = n
                .to_string()
                .bytes()
                .filter(|b| *b != b'0')
                .map(|b| (b - b'0') as i64)
                .product();
            if rng.gen_range(2) == 0 || n.to_string().contains('0') {
                Some(qa(
                    "digit_sum",
                    "medium",
                    format!("What is the sum of the decimal digits of {n}?"),
                    format!("{sum}"),
                    Some(format!("Adding the digits of {n} gives {sum}.")),
                ))
            } else {
                Some(qa(
                    "digit_product",
                    "medium",
                    format!("What is the product of the nonzero decimal digits of {n}?"),
                    format!("{product}"),
                    Some(format!(
                        "Multiplying the decimal digits of {n} gives {product}."
                    )),
                ))
            }
        }
        5 => {
            let mut a = rr(rng, 2, 18);
            let mut b = rr(rng, 2, 18);
            if a == b {
                b += 1;
            }
            if a > b {
                std::mem::swap(&mut a, &mut b);
            }
            let l = lcm(a, b);
            Some(qa(
                "lcm_interval",
                "hard",
                format!(
                    "One bell rings every {a} minutes and another rings every {b} minutes. If they ring together at minute 0, after how many minutes do they next ring together?"
                ),
                format!("{l} minutes"),
                Some(format!(
                    "The first common ring is lcm({a}, {b}) = {l} minutes."
                )),
            ))
        }
        6 => {
            let names = pick_names(rng, 2);
            let n = rr(rng, 2, 60);
            let k = if n % 2 == 0 { n } else { n - 1 };
            let stmt1 = format!("{} says: the number is greater than {k}.", names[0]);
            let stmt2 = format!("{} says: the number is even.", names[1]);
            let truth1 = n > k;
            let truth2 = n % 2 == 0;
            let truthful = if truth1 { names[0] } else { names[1] };
            Some(qa(
                "truth_teller",
                "medium",
                format!(
                    "The secret number is {n}. {stmt1} {stmt2} Exactly one statement is true. Who is telling the truth?"
                ),
                truthful,
                Some(format!(
                    "The statement about being greater than {k} is {}. The statement about being even is {}. Therefore {} is truthful.",
                    if truth1 { "true" } else { "false" },
                    if truth2 { "true" } else { "false" },
                    truthful
                )),
            ))
        }
        7 => {
            let a = rr(rng, 1, 11);
            let b = rr(rng, 2, 12);
            let c = rr(rng, 1, 11);
            let d = rr(rng, 2, 12);
            let left = a * d;
            let right = c * b;
            let (answer, reason) = if left > right {
                (
                    format!("{a}/{b}"),
                    format!("{a} * {d} = {left} > {c} * {b} = {right}, so {a}/{b} is larger."),
                )
            } else if left < right {
                (
                    format!("{c}/{d}"),
                    format!("{a} * {d} = {left} < {c} * {b} = {right}, so {c}/{d} is larger."),
                )
            } else {
                (
                    "They are equal".to_string(),
                    format!(
                        "{a} * {d} = {left} and {c} * {b} = {right}, so the fractions are equal."
                    ),
                )
            };
            Some(qa(
                "comparing_fractions",
                "medium",
                format!("Which fraction is larger: {a}/{b} or {c}/{d}?"),
                answer,
                Some(reason),
            ))
        }
        8 => {
            let k = rr(rng, 2, 9);
            let offset = rr(rng, 1, k - 1).max(1);
            let base = rr(rng, 5, 60);
            let vals = [
                base * k,
                base * k + offset,
                base * k + offset + k,
                (base + 1) * k + offset,
                (base + 2) * k,
            ];
            let divisible: Vec<i64> = vals.iter().copied().filter(|v| v % k == 0).collect();
            let answer = divisible
                .iter()
                .map(|v| v.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            Some(qa(
                "divisibility_filter",
                "easy",
                format!(
                    "From the list {}, which numbers are divisible by {k}?",
                    vals.iter()
                        .map(|v| v.to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
                answer.clone(),
                Some(format!(
                    "Checking remainders modulo {k}: the divisible numbers are {answer}."
                )),
            ))
        }
        9 => {
            let h = rr(rng, 1, 11);
            let m = rr(rng, 0, 5) * 10;
            let minute_angle = 6 * m;
            let hour_angle = 30 * h + m / 2;
            let mut diff = (hour_angle - minute_angle).abs();
            if diff > 180 {
                diff = 360 - diff;
            }
            Some(qa(
                "clock_angle",
                "hard",
                format!(
                    "What is the smaller angle between the hour and minute hands at {h:02}:{m:02}?"
                ),
                format!("{diff} degrees"),
                Some(format!(
                    "Hour hand = 30*{h} + {m}/2 = {hour_angle} degrees; minute hand = 6*{m} = {minute_angle} degrees. Difference = {}, smaller angle = {diff} degrees.",
                    (hour_angle - minute_angle).abs()
                )),
            ))
        }
        10 => {
            let y = rr(rng, 1, 10);
            let b = rr(rng, 2, 25);
            let d = b + y;
            let a_now = b + d;
            Some(qa(
                "age_riddle",
                "hard",
                format!(
                    "A is {d} years older than B. In {y} years, A will be twice as old as B. How old is B now?"
                ),
                format!("{b}"),
                Some(format!(
                    "Let B's age be b. Then b + {d} + {y} = 2(b + {y}), so b = {b}. Now A is {a_now}; in {y} years A is {} and B is {}, and {} = 2 * {}.",
                    a_now + y,
                    b + y,
                    a_now + y,
                    b + y
                )),
            ))
        }
        11 => {
            let year = rr(rng, 1990, 2035);
            let mut m1 = rng.gen_range(12) + 1;
            let mut d1 = rr(rng, 1, month_length(year, m1));
            let mut m2 = rng.gen_range(12) + 1;
            let mut d2 = rr(rng, 1, month_length(year, m2));
            if (m2, d2) < (m1, d1) {
                std::mem::swap(&mut m1, &mut m2);
                std::mem::swap(&mut d1, &mut d2);
            }
            let mut m1b = m1;
            let mut m2b = m2;
            let mut d1b = d1;
            let mut d2b = d2;
            if m1b == m2b && d1b == d2b {
                m2b = if m2b == 12 { 1 } else { m2b + 1 };
                d2b = rr(rng, 1, month_length(year, m2b));
                if (m2b, d2b) < (m1b, d1b) {
                    std::mem::swap(&mut m1b, &mut m2b);
                    std::mem::swap(&mut d1b, &mut d2b);
                }
            }
            let days = day_of_year(year, m2b, d2b) - day_of_year(year, m1b, d1b);
            Some(qa(
                "calendar_span",
                "medium",
                format!(
                    "How many days are from {} {d1b}, {year} to {} {d2b}, {year} (not counting the start date)?",
                    MONTH_NAMES[m1b - 1], MONTH_NAMES[m2b - 1]
                ),
                format!("{days} days"),
                Some(format!(
                    "Day-of-year values are {} and {}; their difference is {days} days.",
                    day_of_year(year, m1b, d1b),
                    day_of_year(year, m2b, d2b)
                )),
            ))
        }
        12 => {
            let capacity = rr(rng, 3, 40);
            let extra = rr(rng, 1, capacity - 1);
            let full = rr(rng, 2, 15);
            let total = full * capacity + extra;
            let trips = full + 1;
            Some(qa(
                "capacity_planning",
                "easy",
                format!(
                    "A ferry can carry at most {capacity} passengers per trip. What is the minimum number of trips needed to carry {total} passengers?"
                ),
                format!("{trips} trips"),
                Some(format!(
                    "{full} full trips carry {}, leaving {extra} passengers, so {trips} trips are required.",
                    full * capacity
                )),
            ))
        }
        13 => {
            let h = rr(rng, 0, 23);
            let m = rr(rng, 0, 59);
            let duration = rr(rng, 20, 300);
            let total = h * 60 + m + duration;
            let end_h = (total / 60) % 24;
            let end_m = total % 60;
            Some(qa(
                "time_duration",
                "easy",
                format!(
                    "A task starts at {h:02}:{m:02} (24-hour clock) and lasts {duration} minutes. What time does it finish? Answer as HH:MM."
                ),
                format!("{end_h:02}:{end_m:02}"),
                Some(format!(
                    "{duration} minutes added to {h:02}:{m:02} gives {end_h:02}:{end_m:02} on a 24-hour clock."
                )),
            ))
        }
        14 => {
            let start_idx = rng.gen_range(26) as i64;
            let step = rr(rng, 2, 5);
            let seq: Vec<char> = (0..4)
                .map(|i| (b'A' + ((start_idx + i * step) % 26) as u8) as char)
                .collect();
            let next = (b'A' + ((start_idx + 4 * step) % 26) as u8) as char;
            Some(qa(
                "letter_sequence",
                "medium",
                format!(
                    "What is the next letter in the sequence: {}?",
                    seq.iter().map(|c| c.to_string()).collect::<Vec<_>>().join(", ")
                ),
                format!("{next}"),
                Some(format!(
                    "The letters advance by {step} positions in the alphabet, wrapping after Z, so the next letter is {next}."
                )),
            ))
        }
        15 => {
            let a = rr(rng, 25, 250);
            let b = rr(rng, 2, 19);
            let q = a / b;
            let r = a % b;
            Some(qa(
                "remainder_division",
                "easy",
                format!("What is the remainder when {a} is divided by {b}?"),
                format!("{r}"),
                Some(format!("{a} = {b} * {q} + {r}, so the remainder is {r}.")),
            ))
        }
        16 => {
            let n = rr(rng, 11, 199);
            let mut prime = true;
            let mut d = 2;
            while d * d <= n {
                if n % d == 0 {
                    prime = false;
                    break;
                }
                d += 1;
            }
            let reason = if prime {
                format!(
                    "No integer from 2 through {} divides {n}, so {n} is prime.",
                    n.isqrt()
                )
            } else {
                format!(
                    "{n} is composite because it has a divisor between 2 and {}.",
                    n.isqrt()
                )
            };
            Some(qa(
                "prime_check",
                "medium",
                format!("Is {n} prime or composite?"),
                if prime { "prime" } else { "composite" },
                Some(reason),
            ))
        }
        17 => {
            let k = rr(rng, 2, 9);
            let lo = rr(rng, 1, 80);
            let hi = lo + rr(rng, 10, 150);
            let count = hi / k - (lo - 1) / k;
            Some(qa(
                "count_multiples",
                "medium",
                format!("How many integers from {lo} to {hi} inclusive are divisible by {k}?"),
                format!("{count}"),
                Some(format!(
                    "Count = floor({hi}/{k}) - floor({}/{k}) = {} - {} = {count}.",
                    lo - 1,
                    hi / k,
                    (lo - 1) / k
                )),
            ))
        }
        _ => {
            let names = pick_names(rng, 4);
            let line = [names[0], names[1], names[2], names[3]];
            Some(qa(
                "line_order",
                "medium",
                format!(
                    "Four friends stand in a line. {} is at the far left. {} is immediately to the left of {}. {} is not third. Who is third from the left?",
                    names[0], names[1], names[2], names[1]
                ),
                names[2],
                Some(format!(
                    "{} is first. The adjacent pair {} then {} can occupy positions 2-3 or 3-4; positions 3-4 would put {} third, which is forbidden. So the line is {} and the third person is {}.",
                    names[0], names[1], names[2], names[1], line.join(", "), names[2]
                )),
            ))
        }
    }
}
