use zero_core::Rng;

use super::{gcd, lcm, pick_names, qa, reduced_fraction, rr, signed, Content};

pub(super) const FAMILIES: usize = 18;

pub(super) fn variant(variant: usize, rng: &mut Rng) -> Option<Content> {
    match variant % FAMILIES {
        0 => {
            let a = rr(rng, 3, 30);
            let b = rr(rng, 2, 14);
            let c = rr(rng, 2, 11);
            let d = rr(rng, 1, 40);
            let bc = b * c;
            let ans = match rng.gen_range(3) {
                0 => a + bc - d,
                1 => (a + b) * c - d,
                _ => a + b * (c - d),
            };
            let reasoning = match rng.gen_range(3) {
                0 => format!("Multiply first: {b} * {c} = {bc}. Then {a} + {bc} - {d} = {ans}."),
                1 => format!(
                    "Parentheses first: ({a} + {b}) * {c} - {d} = {} * {c} - {d} = {ans}.",
                    a + b
                ),
                _ => format!(
                    "Parentheses first: {a} + {b} * ({c} - {d}) = {a} + {b} * {} = {ans}.",
                    c - d
                ),
            };
            let prompt = match rng.gen_range(3) {
                0 => format!("Evaluate {a} + {b} * {c} - {d}. Give the final integer."),
                1 => format!("Compute ({a} + {b}) * {c} - {d}."),
                _ => format!("What is the value of {a} + {b} * ({c} - {d})?"),
            };
            Some(qa(
                "arithmetic_precedence",
                "easy",
                prompt,
                format!("{ans}"),
                Some(reasoning),
            ))
        }
        1 => {
            let x = rr(rng, -12, 15);
            let a = rr(rng, 2, 11);
            let b = rr(rng, -25, 25);
            let c = a * x + b;
            Some(qa(
                "linear_equation",
                "medium",
                format!("Solve for x: {a}x {} = {c}.", signed(b)),
                format!("x = {x}"),
                Some(format!(
                    "Subtract the constant: {a}x = {c} - ({b}) = {}. Divide by {a}: x = {x}.",
                    c - b
                )),
            ))
        }
        2 => {
            let p = rr(rng, 2, 19) * 5;
            let n = rr(rng, 4, 80) * 20;
            let ans = n * p / 100;
            match rng.gen_range(3) {
                0 => Some(qa(
                    "percentage",
                    "medium",
                    format!("What is {p}% of {n}?"),
                    format!("{ans}"),
                    Some(format!("{p}% = {p}/100, and {p}/100 * {n} = {ans}.")),
                )),
                1 => Some(qa(
                    "percentage",
                    "medium",
                    format!("{ans} is {p}% of what number?"),
                    format!("{n}"),
                    Some(format!(
                        "Let the unknown be x. {p}/100 * x = {ans}, so x = {ans} * 100 / {p} = {n}."
                    )),
                )),
                _ => Some(qa(
                    "percentage",
                    "medium",
                    format!(
                        "A jacket costs ${n}. It is discounted by {p}%. What is the sale price?"
                    ),
                    format!("${}", n - ans),
                    Some(format!(
                        "Discount = {p}/100 * {n} = {ans}. Sale price = {n} - {ans} = ${}.",
                        n - ans
                    )),
                )),
            }
        }
        3 => {
            let names = pick_names(rng, 2);
            match rng.gen_range(4) {
                0 => {
                    let shelves = rr(rng, 4, 28);
                    let boxes = rr(rng, 6, 32);
                    let shipped = rr(rng, 1, shelves * boxes - 1);
                    let ans = shelves * boxes - shipped;
                    Some(qa(
                        "word_problem",
                        "easy",
                        format!(
                            "A warehouse has {shelves} shelves with {boxes} boxes on each shelf. It ships {shipped} boxes. How many boxes remain?"
                        ),
                        format!("{ans} boxes"),
                        Some(format!(
                            "Total is {shelves} * {boxes} = {}. Remaining = {} - {shipped} = {ans}.",
                            shelves * boxes,
                            shelves * boxes
                        )),
                    ))
                }
                1 => {
                    let pages = rr(rng, 12, 45);
                    let days = rr(rng, 3, 14);
                    let done = rr(rng, 1, pages * days - 1);
                    let ans = pages * days - done;
                    Some(qa(
                        "word_problem",
                        "easy",
                        format!(
                            "{} plans to read {pages} pages per day for {days} days. After reading {done} pages, how many pages remain?",
                            names[0]
                        ),
                        format!("{ans} pages"),
                        Some(format!(
                            "Planned total = {pages} * {days} = {}. Remaining = {} - {done} = {ans}.",
                            pages * days,
                            pages * days
                        )),
                    ))
                }
                2 => {
                    let buses = rr(rng, 3, 12);
                    let seats = rr(rng, 20, 55);
                    let extra = rr(rng, 1, seats);
                    let people = buses * seats + extra;
                    let needed = buses + 1;
                    Some(qa(
                        "word_problem",
                        "medium",
                        format!(
                            "{people} students are going on a trip. Each bus holds {seats} students. What is the minimum number of buses needed?"
                        ),
                        format!("{needed} buses"),
                        Some(format!(
                            "{buses} buses hold {} students, leaving {extra} students, so one more bus is needed: {needed} buses.",
                            buses * seats
                        )),
                    ))
                }
                _ => {
                    let liters = rr(rng, 4, 18);
                    let bottles = rr(rng, 3, 12);
                    let used = rr(rng, 1, liters * bottles - 1);
                    let ans = liters * bottles - used;
                    Some(qa(
                        "word_problem",
                        "easy",
                        format!(
                            "{} buys {bottles} bottles that each hold {liters} liters of water. After using {used} liters, how many liters are left?",
                            names[0]
                        ),
                        format!("{ans} liters"),
                        Some(format!(
                            "Starting volume = {liters} * {bottles} = {} liters; {} - {used} = {ans} liters.",
                            liters * bottles,
                            liters * bottles
                        )),
                    ))
                }
            }
        }
        4 => {
            let a = rr(rng, 12, 180);
            let mut b = rr(rng, 12, 180);
            if a == b {
                b += 7;
            }
            let g = gcd(a, b);
            let l = lcm(a, b);
            if rng.gen_range(2) == 0 {
                Some(qa(
                    "gcd",
                    "hard",
                    format!("Find the greatest common divisor of {a} and {b}."),
                    format!("{g}"),
                    Some(format!(
                        "Applying the Euclidean algorithm to {a} and {b} gives gcd = {g}."
                    )),
                ))
            } else {
                Some(qa(
                    "lcm",
                    "hard",
                    format!("Find the least common multiple of {a} and {b}."),
                    format!("{l}"),
                    Some(format!(
                        "gcd({a}, {b}) = {g}, so lcm = {a} * {b} / {g} = {l}."
                    )),
                ))
            }
        }
        5 => {
            if rng.gen_range(2) == 0 {
                let start = rr(rng, 1, 25);
                let step = rr(rng, 2, 12);
                let seq: Vec<i64> = (0..5).map(|i| start + i * step).collect();
                let next = start + 5 * step;
                Some(qa(
                    "sequence_next",
                    "medium",
                    format!(
                        "What is the next number in the sequence: {}?",
                        seq.iter()
                            .map(|x| x.to_string())
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                    format!("{next}"),
                    Some(format!(
                        "Each term increases by {step}; {} + {step} = {next}.",
                        seq[4]
                    )),
                ))
            } else {
                let start = rr(rng, 1, 7);
                let ratio = rr(rng, 2, 4);
                let mut seq = Vec::new();
                let mut v = start;
                for _ in 0..4 {
                    seq.push(v);
                    v *= ratio;
                }
                Some(qa(
                    "geometric_sequence",
                    "hard",
                    format!(
                        "Find the next number in the geometric sequence: {}.",
                        seq.iter()
                            .map(|x| x.to_string())
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                    format!("{v}"),
                    Some(format!(
                        "Each term is multiplied by {ratio}; {} * {ratio} = {v}.",
                        seq[3]
                    )),
                ))
            }
        }
        6 => {
            let n = rr(rng, 4, 6);
            let mut vals: Vec<i64> = (0..n - 1).map(|_| rr(rng, 3, 40)).collect();
            let sum_s: i64 = vals.iter().sum();
            let total = ((sum_s + 1 + n - 1) / n) * n;
            let last = total - sum_s;
            vals.push(last);
            let mean = total / n;
            Some(qa(
                "average",
                "easy",
                format!(
                    "Find the mean of these {} numbers: {}.",
                    vals.len(),
                    vals.iter()
                        .map(|x| x.to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
                format!("{mean}"),
                Some(format!(
                    "Sum = {}; divide by {} to get the mean: {mean}.",
                    vals.iter().sum::<i64>(),
                    vals.len()
                )),
            ))
        }
        7 => {
            let names = pick_names(rng, 2);
            let a = rr(rng, 1, 7);
            let mut b = rr(rng, 1, 7);
            if b == a {
                b += 1;
            }
            let k = rr(rng, 2, 14);
            let total = (a + b) * k;
            let share = a * k;
            Some(qa(
                "ratio_share",
                "medium",
                format!(
                    "{total} candies are shared between {} and {} in the ratio {a}:{b}. How many candies does {} receive?",
                    names[0], names[1], names[0]
                ),
                format!("{share} candies"),
                Some(format!(
                    "Total parts = {a} + {b} = {}. One part = {total} / {} = {k}; {} gets {a} * {k} = {share}.",
                    a + b,
                    a + b,
                    names[0]
                )),
            ))
        }
        8 => {
            match rng.gen_range(5) {
                0 => {
                    let w = rr(rng, 3, 25);
                    let h = rr(rng, 3, 25);
                    Some(qa(
                        "geometry_area",
                        "easy",
                        format!(
                            "A rectangle has length {w} cm and width {h} cm. What is its area in square centimeters?"
                        ),
                        format!("{} cm^2", w * h),
                        Some(format!("Area = length * width = {w} * {h} = {} cm^2.", w * h)),
                    ))
                }
                1 => {
                    let w = rr(rng, 3, 25);
                    let h = rr(rng, 3, 25);
                    Some(qa(
                        "geometry_perimeter",
                        "easy",
                        format!(
                            "A rectangle has length {w} cm and width {h} cm. What is its perimeter in centimeters?"
                        ),
                        format!("{} cm", 2 * (w + h)),
                        Some(format!(
                            "Perimeter = 2 * (length + width) = 2 * ({w} + {h}) = {} cm.",
                            2 * (w + h)
                        )),
                    ))
                }
                2 => {
                    let base = rr(rng, 3, 20) * 2;
                    let height = rr(rng, 3, 20);
                    Some(qa(
                        "geometry_area",
                        "medium",
                        format!(
                            "A triangle has base {base} cm and height {height} cm. What is its area in square centimeters?"
                        ),
                        format!("{} cm^2", base * height / 2),
                        Some(format!(
                            "Area = (1/2) * base * height = (1/2) * {base} * {height} = {} cm^2.",
                            base * height / 2
                        )),
                    ))
                }
                3 => {
                    let base = rr(rng, 4, 20);
                    let height = rr(rng, 4, 20);
                    Some(qa(
                        "geometry_area",
                        "easy",
                        format!(
                            "A parallelogram has base {base} cm and height {height} cm. What is its area in square centimeters?"
                        ),
                        format!("{} cm^2", base * height),
                        Some(format!(
                            "Area = base * height = {base} * {height} = {} cm^2.",
                            base * height
                        )),
                    ))
                }
                _ => {
                    let side = rr(rng, 3, 25);
                    Some(qa(
                        "geometry_perimeter",
                        "easy",
                        format!("A square has side length {side} cm. What is its perimeter in centimeters?"),
                        format!("{} cm", 4 * side),
                        Some(format!("Perimeter = 4 * side = 4 * {side} = {} cm.", 4 * side)),
                    ))
                }
            }
        }
        9 => {
            let v = rr(rng, 4, 60);
            let t = rr(rng, 2, 9);
            let d = v * t;
            if rng.gen_range(2) == 0 {
                Some(qa(
                    "speed_distance_time",
                    "easy",
                    format!(
                        "A cyclist rides at a constant speed of {v} km/h for {t} hours. How many kilometers does the cyclist travel?"
                    ),
                    format!("{d} km"),
                    Some(format!("distance = speed * time = {v} * {t} = {d} km.")),
                ))
            } else {
                Some(qa(
                    "speed_distance_time",
                    "medium",
                    format!(
                        "A train travels {d} km in {t} hours at constant speed. What is its speed in km/h?"
                    ),
                    format!("{v} km/h"),
                    Some(format!("speed = distance / time = {d} / {t} = {v} km/h.")),
                ))
            }
        }
        10 => {
            let d1 = rr(rng, 2, 9);
            let d2 = rr(rng, 2, 9);
            let n1 = rr(rng, 1, d1 * 2 - 1);
            let n2 = rr(rng, 1, d2 * 2 - 1);
            let (num, den, expr) = match rng.gen_range(3) {
                0 => (n1 * d2 + n2 * d1, d1 * d2, format!("{n1}/{d1} + {n2}/{d2}")),
                1 => (n1 * d2 - n2 * d1, d1 * d2, format!("{n1}/{d1} - {n2}/{d2}")),
                _ => (n1 * n2, d1 * d2, format!("{n1}/{d1} * {n2}/{d2}")),
            };
            let ans = reduced_fraction(num, den);
            Some(qa(
                "fraction_arithmetic",
                "medium",
                format!("Compute {expr}. Give the answer as a reduced fraction or integer."),
                ans.clone(),
                Some(format!(
                    "Combine over a common denominator to get {num}/{den}, which reduces to {ans}."
                )),
            ))
        }
        11 => {
            let unit = rr(rng, 2, 18);
            let a = rr(rng, 2, 9);
            let b = rr(rng, 3, 15);
            let c = a * unit;
            let cost = b * unit;
            Some(qa(
                "proportion",
                "medium",
                format!(
                    "If {a} notebooks cost ${c}, how much do {b} notebooks cost at the same price per notebook?"
                ),
                format!("${cost}"),
                Some(format!(
                    "One notebook costs {c} / {a} = ${unit}; {b} notebooks cost {b} * {unit} = ${cost}."
                )),
            ))
        }
        12 => {
            let p = rr(rng, 1, 20) * 100;
            let r = rr(rng, 2, 10);
            let t = rr(rng, 1, 6);
            let interest = p * r * t / 100;
            Some(qa(
                "simple_interest",
                "medium",
                format!(
                    "Find the simple interest on ${p} at {r}% per year for {t} years. Use I = P * r * t / 100."
                ),
                format!("${interest}"),
                Some(format!(
                    "I = {p} * {r} * {t} / 100 = ${interest}."
                )),
            ))
        }
        13 => {
            let r1 = rr(rng, -8, 7);
            let mut r2 = rr(rng, -8, 8);
            if r2 == r1 {
                r2 += 1;
            }
            let b = -(r1 + r2);
            let c = r1 * r2;
            let bterm = if b >= 0 {
                format!("+ {b}x")
            } else {
                format!("- {}x", -b)
            };
            let cterm = if c >= 0 {
                format!("+ {c}")
            } else {
                format!("- {}", -c)
            };
            let (lo, hi) = if r1 <= r2 { (r1, r2) } else { (r2, r1) };
            Some(qa(
                "quadratic_equation",
                "hard",
                format!("Solve x^2 {bterm} {cterm} = 0."),
                format!("x = {lo} or x = {hi}"),
                Some(format!(
                    "The polynomial factors as (x - ({r1}))(x - ({r2})) = 0, so the roots are {lo} and {hi}."
                )),
            ))
        }
        14 => {
            let x = rr(rng, -6, 8);
            let y = rr(rng, -6, 8);
            let a = rr(rng, 2, 6);
            let b = rr(rng, 1, 5);
            let c = rr(rng, 1, 5);
            let d = rr(rng, 2, 6);
            if a * d - b * c == 0 {
                return None;
            }
            let e = a * x + b * y;
            let f = c * x + d * y;
            Some(qa(
                "linear_system",
                "hard",
                format!("Solve the system:\n{a}x + {b}y = {e}\n{c}x + {d}y = {f}"),
                format!("x = {x}, y = {y}"),
                Some(format!(
                    "Eliminate one variable (determinant {}), then back-substitute to obtain x = {x}, y = {y}.",
                    a * d - b * c
                )),
            ))
        }
        15 => {
            let red = rr(rng, 3, 8);
            let blue = rr(rng, 2, 7);
            let total = red + blue;
            let num = red * (red - 1);
            let den = total * (total - 1);
            let ans = reduced_fraction(num, den);
            Some(qa(
                "probability_marbles",
                "hard",
                format!(
                    "A bag has {red} red and {blue} blue marbles. Two marbles are drawn without replacement. What is the probability that both are red? Give a reduced fraction."
                ),
                ans.clone(),
                Some(format!(
                    "P(first red) = {red}/{total}; after removing one red, P(second red) = {}/{}. Product = {num}/{den} = {ans}.",
                    red - 1,
                    total - 1
                )),
            ))
        }
        16 => {
            let price = rr(rng, 4, 60) * 10;
            let discount = rr(rng, 1, 9) * 5;
            let sale = price - price * discount / 100;
            Some(qa(
                "discount_sale",
                "medium",
                format!(
                    "A backpack costs ${price}. A store offers a {discount}% discount. What is the final price?"
                ),
                format!("${sale}"),
                Some(format!(
                    "Discount = {discount}% of {price} = {}. Final price = {price} - {} = ${sale}.",
                    price * discount / 100,
                    price * discount / 100
                )),
            ))
        }
        17 => {
            let names = pick_names(rng, 2);
            let d = rr(rng, 3, 16);
            let y = rr(rng, 1, 12);
            let b_now = d - y;
            let a_now = b_now + d;
            Some(qa(
                "age_word_problem",
                "hard",
                format!(
                    "{} is {d} years older than {}. In {y} years, {} will be twice as old as {}. How old is {} now?",
                    names[0], names[1], names[0], names[1], names[1]
                ),
                format!("{} years old", b_now),
                Some(format!(
                    "Let {}'s age be b. Then (b + {d}) + {y} = 2(b + {y}), which gives b = {b_now}. Check: {} will be {} and {} will be {} in {y} years.",
                    names[1],
                    names[0],
                    a_now + y,
                    names[1],
                    b_now + y
                )),
            ))
        }
        _ => None,
    }
}
