use zero_core::Rng;

use super::{ascii_word, curated_qa, month_length, qa, rr, Content};

pub(super) const FAMILIES: usize = 16;

const MONTHS: [&str; 12] = [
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

const CURATED_FACTS: [(&str, &str); 64] = [
    ("What is the capital of France?", "The capital of France is Paris."),
    ("What is the capital of Japan?", "The capital of Japan is Tokyo."),
    ("What is the capital of India?", "The capital of India is New Delhi."),
    ("What is the capital of the United Kingdom?", "The capital of the United Kingdom is London."),
    ("What is the capital of Italy?", "The capital of Italy is Rome."),
    ("What is the capital of Egypt?", "The capital of Egypt is Cairo."),
    ("What is the capital of Canada?", "The capital of Canada is Ottawa."),
    ("What is the capital of Australia?", "The capital of Australia is Canberra."),
    ("Which continent is the Sahara Desert on?", "The Sahara Desert is in Africa."),
    ("Which ocean is the largest on Earth?", "The Pacific Ocean is the largest ocean on Earth."),
    ("Which is the longest river in Africa?", "The Nile is the longest river in Africa."),
    ("What is the largest planet in the Solar System?", "Jupiter is the largest planet in the Solar System."),
    ("What is the closest planet to the Sun?", "Mercury is the closest planet to the Sun."),
    ("How many days are in a common year?", "A common year has 365 days."),
    ("How many days are in a leap year?", "A leap year has 366 days."),
    ("How many hours are in a day?", "A day has 24 hours."),
    ("How many minutes are in an hour?", "An hour has 60 minutes."),
    ("How many seconds are in a minute?", "A minute has 60 seconds."),
    ("How many degrees are in a right angle?", "A right angle is 90 degrees."),
    ("How many degrees are in a full circle?", "A full circle is 360 degrees."),
    ("How many sides does a triangle have?", "A triangle has three sides."),
    ("How many sides does a hexagon have?", "A hexagon has six sides."),
    ("What is the value of pi rounded to two decimal places?", "Pi is approximately 3.14."),
    ("What does HTTP stand for?", "HTTP stands for Hypertext Transfer Protocol."),
    ("What does URL stand for?", "URL stands for Uniform Resource Locator."),
    ("What does CPU stand for?", "CPU stands for Central Processing Unit."),
    ("What does RAM stand for?", "RAM stands for Random Access Memory."),
    ("What does ASCII stand for?", "ASCII stands for American Standard Code for Information Interchange."),
    ("What does HTML stand for?", "HTML stands for Hypertext Markup Language."),
    ("What does SQL stand for?", "SQL stands for Structured Query Language."),
    ("What does JSON stand for?", "JSON stands for JavaScript Object Notation."),
    ("What does PDF stand for?", "PDF stands for Portable Document Format."),
    ("What is the binary representation of decimal 5?", "Decimal 5 is 101 in binary."),
    ("What is the binary representation of decimal 10?", "Decimal 10 is 1010 in binary."),
    ("What is the hexadecimal representation of decimal 15?", "Decimal 15 is F in hexadecimal."),
    ("What is the hexadecimal representation of decimal 255?", "Decimal 255 is FF in hexadecimal."),
    ("What is the Roman numeral for 10?", "The Roman numeral for 10 is X."),
    ("What is the Roman numeral for 50?", "The Roman numeral for 50 is L."),
    ("What is the Roman numeral for 100?", "The Roman numeral for 100 is C."),
    ("How many letters are in the modern English alphabet?", "The modern English alphabet has 26 letters."),
    ("How many vowels are commonly recognized in English?", "English commonly recognizes five vowel letters: A, E, I, O, and U."),
    ("What is a noun?", "A noun is a word that names a person, place, thing, or idea."),
    ("What is a verb?", "A verb is a word that describes an action, occurrence, or state of being."),
    ("What is an adjective?", "An adjective is a word that describes or modifies a noun."),
    ("What is an adverb?", "An adverb is a word that modifies a verb, adjective, or another adverb."),
    ("What is a synonym?", "A synonym is a word with the same or nearly the same meaning as another word."),
    ("What is an antonym?", "An antonym is a word with the opposite meaning of another word."),
    ("What is a metaphor?", "A metaphor is a direct comparison that describes one thing as another without using like or as."),
    ("What is a simile?", "A simile is a comparison using like or as."),
    ("What does the prefix 'un-' usually mean?", "The prefix 'un-' usually means 'not' or 'the opposite of'."),
    ("What is the past tense of the verb 'go'?", "The past tense of 'go' is 'went'."),
    ("What is the plural of 'child'?", "The plural of 'child' is 'children'."),
    ("What is the plural of 'mouse'?", "The plural of 'mouse' is 'mice'."),
    ("How many continents are commonly counted on Earth?", "Earth is commonly described as having seven continents."),
    ("Which line of latitude divides Earth into Northern and Southern Hemispheres?", "The equator divides Earth into the Northern and Southern Hemispheres."),
    ("What is the freezing point of water in degrees Fahrenheit at standard pressure?", "At standard atmospheric pressure, water freezes at 32 degrees Fahrenheit."),
    ("What is the boiling point of water in degrees Fahrenheit at standard pressure?", "At standard atmospheric pressure, water boils at 212 degrees Fahrenheit."),
    ("How many centimeters are in one meter?", "There are 100 centimeters in one meter."),
    ("How many meters are in one kilometer?", "There are 1,000 meters in one kilometer."),
    ("How many grams are in one kilogram?", "There are 1,000 grams in one kilogram."),
    ("How many milliliters are in one liter?", "There are 1,000 milliliters in one liter."),
    ("How many ounces are in one pound?", "There are 16 ounces in one pound."),
    ("What is the square root of 144?", "The square root of 144 is 12."),
    ("What is 2 to the power of 10?", "2 to the power of 10 is 1,024."),
];

fn to_roman(mut n: i64) -> String {
    const TABLE: [(i64, &str); 13] = [
        (1000, "M"),
        (900, "CM"),
        (500, "D"),
        (400, "CD"),
        (100, "C"),
        (90, "XC"),
        (50, "L"),
        (40, "XL"),
        (10, "X"),
        (9, "IX"),
        (5, "V"),
        (4, "IV"),
        (1, "I"),
    ];
    let mut out = String::new();
    for (v, s) in TABLE {
        while n >= v {
            out.push_str(s);
            n -= v;
        }
    }
    out
}

fn from_roman(s: &str) -> Option<i64> {
    let vals = |c: char| -> Option<i64> {
        match c {
            'I' => Some(1),
            'V' => Some(5),
            'X' => Some(10),
            'L' => Some(50),
            'C' => Some(100),
            'D' => Some(500),
            'M' => Some(1000),
            _ => None,
        }
    };
    let chars: Vec<char> = s.chars().collect();
    let mut total = 0;
    let mut i = 0;
    while i < chars.len() {
        let v = vals(chars[i])?;
        if i + 1 < chars.len() {
            let next = vals(chars[i + 1])?;
            if v < next {
                total += next - v;
                i += 2;
                continue;
            }
        }
        total += v;
        i += 1;
    }
    Some(total)
}

fn caesar(word: &str, shift: usize) -> String {
    word.chars()
        .map(|c| {
            if c.is_ascii_lowercase() {
                (((c as u8 - b'a' + shift as u8) % 26) + b'a') as char
            } else {
                c
            }
        })
        .collect()
}

pub(super) fn variant(variant: usize, rng: &mut Rng) -> Option<Content> {
    match variant % FAMILIES {
        0 => {
            let n = rr(rng, 0, 255);
            let bin = format!("{n:08b}");
            Some(qa(
                "binary_conversion",
                "medium",
                format!("Convert decimal {n} to an 8-bit binary string without a prefix."),
                bin.clone(),
                Some(format!(
                    "Using place values 128, 64, 32, 16, 8, 4, 2, 1 for {n} and padding to 8 bits gives {bin}."
                )),
            ))
        }
        1 => {
            let n = rr(rng, 16, 4095);
            let hex = format!("{n:X}");
            Some(qa(
                "hex_conversion",
                "medium",
                format!("Convert decimal {n} to uppercase hexadecimal without a 0x prefix."),
                hex.clone(),
                Some(format!(
                    "Repeated division by 16 with remainders written as 0-9/A-F gives {hex}."
                )),
            ))
        }
        2 => {
            let n = rr(rng, 1, 3999);
            let roman = to_roman(n);
            Some(qa(
                "roman_numeral",
                "hard",
                format!("Convert the integer {n} to a Roman numeral using standard subtractive notation."),
                roman.clone(),
                Some(format!(
                    "Greedy subtraction of the largest Roman place values for {n} yields {roman}."
                )),
            ))
        }
        3 => {
            let year = rr(rng, 1900, 2100);
            let month_idx = rng.gen_range(12);
            let month = month_idx + 1;
            let days = month_length(year, month);
            let name = MONTHS[month_idx];
            Some(qa(
                "calendar_days",
                "easy",
                format!("How many days are in {name} {year}? Use the Gregorian leap-year rule."),
                format!("{days} days"),
                Some(if name == "February" {
                    format!(
                        "{year} is {} leap year, so February has {days} days.",
                        if month_length(year, 2) == 29 {
                            "a"
                        } else {
                            "not a"
                        }
                    )
                } else {
                    format!("{name} has {days} days in the Gregorian calendar.")
                }),
            ))
        }
        4 => {
            let hour = rr(rng, 0, 23);
            let minute = rr(rng, 0, 59);
            let add = rr(rng, 1, 100) * 5;
            let total = (hour * 60 + minute + add).rem_euclid(24 * 60);
            let h2 = total / 60;
            let m2 = total % 60;
            Some(qa(
                "clock_arithmetic",
                "medium",
                format!(
                    "A 24-hour clock shows {hour:02}:{minute:02}. What time will it show {add} minutes later? Answer as HH:MM."
                ),
                format!("{h2:02}:{m2:02}"),
                Some(format!(
                    "Adding {add} minutes and wrapping modulo 24 hours gives {h2:02}:{m2:02}."
                )),
            ))
        }
        5 => {
            let x = rr(rng, 2, 80);
            let choices: [(&str, &str, i64); 10] = [
                ("kilometers", "meters", 1000),
                ("kilograms", "grams", 1000),
                ("minutes", "seconds", 60),
                ("liters", "milliliters", 1000),
                ("hours", "minutes", 60),
                ("meters", "centimeters", 100),
                ("days", "hours", 24),
                ("meters", "millimeters", 1000),
                ("grams", "milligrams", 1000),
                ("weeks", "days", 7),
            ];
            let (from, to, mult) = choices[rng.gen_range(choices.len())];
            let ans = x * mult;
            let singular = from.trim_end_matches('s');
            Some(qa(
                "unit_conversion",
                "easy",
                format!("Convert {x} {from} to {to}."),
                format!("{ans} {to}"),
                Some(format!(
                    "1 {singular} = {mult} {to}, so {x} * {mult} = {ans} {to}."
                )),
            ))
        }
        6 => match rng.gen_range(3) {
            0 => {
                let n = rr(rng, 5, 255);
                let bin = format!("{n:b}");
                Some(qa(
                    "base_to_decimal",
                    "medium",
                    format!("Convert the binary number {bin} to decimal."),
                    format!("{n}"),
                    Some(format!("{bin} in base 2 equals {n} in base 10.")),
                ))
            }
            1 => {
                let n = rr(rng, 16, 4095);
                let hex = format!("{n:X}");
                Some(qa(
                    "base_to_decimal",
                    "medium",
                    format!("Convert the hexadecimal number {hex} to decimal."),
                    format!("{n}"),
                    Some(format!("{hex} in base 16 equals {n} in base 10.")),
                ))
            }
            _ => {
                let n = rr(rng, 8, 511);
                let oct = format!("{n:o}");
                Some(qa(
                    "base_to_decimal",
                    "hard",
                    format!("Convert the octal number {oct} to decimal."),
                    format!("{n}"),
                    Some(format!("{oct} in base 8 equals {n} in base 10.")),
                ))
            }
        },
        7 => {
            let word = ascii_word(rng);
            let shift = rr(rng, 1, 13) as usize;
            let encoded = caesar(&word, shift);
            Some(qa(
                "caesar_cipher",
                "medium",
                format!(
                    "Apply a Caesar cipher shift of +{shift} to the lowercase word \"{word}\". What is the encoded word?"
                ),
                encoded.clone(),
                Some(format!(
                    "Shift each letter of \"{word}\" forward by {shift} positions in the alphabet (wrapping after z), giving \"{encoded}\"."
                )),
            ))
        }
        8 => {
            let words = [
                "river", "garden", "planet", "window", "silver", "market", "candle", "forest",
            ];
            let n = rr(rng, 3, 5) as usize;
            let mut picked = Vec::new();
            while picked.len() < n {
                let w = words[rng.gen_range(words.len())];
                if !picked.contains(&w) {
                    picked.push(w);
                }
            }
            let text = picked.join(" ");
            let vowels = text.chars().filter(|c| "aeiou".contains(*c)).count();
            let chars = text.chars().count();
            Some(qa(
                "text_stats",
                "easy",
                format!("For the text \"{text}\", how many words, vowels (a, e, i, o, u), and characters (including spaces) are there? Answer as word/vowel/character counts."),
                format!("{n}/{vowels}/{chars}"),
                Some(format!(
                    "The sentence has {n} words, {vowels} vowels, and {chars} characters including spaces."
                )),
            ))
        }
        9 => {
            let word = ascii_word(rng);
            let make_palindrome = rng.gen_range(2) == 0;
            let check_word = if make_palindrome {
                let rev: String = word.chars().rev().collect();
                format!("{word}{rev}")
            } else {
                let rev: String = word.chars().rev().collect();
                if rev == word {
                    format!("{word}x")
                } else {
                    rev
                }
            };
            let reversed: String = check_word.chars().rev().collect();
            let is_pal = reversed == check_word;
            let answer = if is_pal { "yes" } else { "no" };
            Some(qa(
                "palindrome_check",
                "easy",
                format!("Is the string \"{check_word}\" a palindrome? Answer yes or no."),
                answer,
                Some(format!(
                    "Reversing \"{check_word}\" gives \"{reversed}\"; the string is {} a palindrome.",
                    if is_pal { "indeed" } else { "not" }
                )),
            ))
        }
        10 => {
            let n = rr(rng, 5, 8);
            let vals: Vec<i64> = (0..n).map(|_| rr(rng, -30, 80)).collect();
            let mut sorted = vals.clone();
            let desc = rng.gen_range(2) == 0;
            sorted.sort();
            if desc {
                sorted.reverse();
            }
            let answer = sorted
                .iter()
                .map(|x| x.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            Some(qa(
                "sort_numbers",
                "easy",
                format!(
                    "Sort these numbers in {} order and separate them with commas: {}.",
                    if desc { "descending" } else { "ascending" },
                    vals.iter()
                        .map(|x| x.to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
                answer.clone(),
                Some(format!(
                    "Comparing the values and ordering them {} gives {answer}.",
                    if desc { "descending" } else { "ascending" }
                )),
            ))
        }
        11 => {
            let n = rr(rng, 1, 3999);
            let roman = to_roman(n);
            let decoded = from_roman(&roman).unwrap_or(n);
            Some(qa(
                "roman_to_decimal",
                "medium",
                format!("Convert the Roman numeral {roman} to a decimal integer."),
                format!("{decoded}"),
                Some(format!(
                    "Reading the Roman numeral {roman} with subtractive pairs yields {decoded}."
                )),
            ))
        }
        12 => {
            let c = rr(rng, -20, 45) * 5;
            let f = c * 9 / 5 + 32;
            if rng.gen_range(2) == 0 {
                Some(qa(
                    "temperature_conversion",
                    "medium",
                    format!(
                        "Convert {c} degrees Celsius to degrees Fahrenheit using F = C * 9/5 + 32."
                    ),
                    format!("{f} degrees Fahrenheit"),
                    Some(format!("F = {c} * 9/5 + 32 = {f} degrees Fahrenheit.")),
                ))
            } else {
                let k = c + 273;
                Some(qa(
                    "temperature_conversion",
                    "easy",
                    format!("Convert {c} degrees Celsius to kelvin using K = C + 273. (Use 273 as the offset.)"),
                    format!("{k} K"),
                    Some(format!("K = {c} + 273 = {k} K.")),
                ))
            }
        }
        13 => {
            let h = rr(rng, 8, 20);
            let m = rr(rng, 0, 11) * 5;
            let length = rr(rng, 45, 180);
            let start = h * 60 + m;
            let end = start + length;
            let eh = (end / 60) % 24;
            let em = end % 60;
            Some(qa(
                "time_duration",
                "easy",
                format!(
                    "An event starts at {h:02}:{m:02} and lasts {length} minutes. What time does it end? Answer as HH:MM."
                ),
                format!("{eh:02}:{em:02}"),
                Some(format!(
                    "{h:02}:{m:02} plus {length} minutes is {eh:02}:{em:02}."
                )),
            ))
        }
        14 => {
            let n = rr(rng, 100, 9999);
            let rev: String = n.to_string().chars().rev().collect();
            let rev_num = rev.parse::<i64>().unwrap_or(0);
            Some(qa(
                "digit_reverse",
                "easy",
                format!("Reverse the decimal digits of {n}. Remove any leading zeros from the reversed result."),
                format!("{rev_num}"),
                Some(format!(
                    "Writing the digits of {n} in reverse order yields {rev}, which as an integer is {rev_num}."
                )),
            ))
        }
        15 => {
            let (q, a) = CURATED_FACTS[rng.gen_range(CURATED_FACTS.len())];
            if q.is_empty() {
                return None;
            }
            Some(curated_qa("curated_general_fact", "easy", q, a))
        }
        _ => None,
    }
}
