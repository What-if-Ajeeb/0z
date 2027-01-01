use zero_core::Rng;

use super::{curated_qa, qa, rr, Content};

pub(super) const FAMILIES: usize = 19;

// Basic, uncontroversial definitions authored for this dataset. These are not
// copied from an external corpus and are honestly marked as manually curated
// rather than programmatically verified.
const CURATED_FACTS: [(&str, &str); 65] = [
    (
        "What is the SI unit of force?",
        "The newton (N) is the SI unit of force; one newton is one kilogram meter per second squared.",
    ),
    (
        "What is the SI unit of energy?",
        "The joule (J) is the SI unit of energy; one joule is one newton meter.",
    ),
    (
        "What is the SI unit of power?",
        "The watt (W) is the SI unit of power; one watt is one joule per second.",
    ),
    (
        "What is the SI unit of electric current?",
        "The ampere (A) is the SI unit of electric current.",
    ),
    (
        "What is the SI unit of pressure?",
        "The pascal (Pa) is the SI unit of pressure; one pascal is one newton per square meter.",
    ),
    (
        "What is the SI unit of frequency?",
        "The hertz (Hz) is the SI unit of frequency; one hertz is one cycle per second.",
    ),
    (
        "What is the approximate speed of light in vacuum?",
        "The speed of light in vacuum is exactly 299,792,458 meters per second.",
    ),
    (
        "What is the chemical formula of water?",
        "Water has the chemical formula H2O: two hydrogen atoms and one oxygen atom per molecule.",
    ),
    (
        "What is the chemical symbol for oxygen?",
        "The chemical symbol for oxygen is O.",
    ),
    (
        "What is the chemical symbol for carbon?",
        "The chemical symbol for carbon is C.",
    ),
    (
        "What is the chemical symbol for sodium?",
        "The chemical symbol for sodium is Na.",
    ),
    (
        "What is the chemical symbol for iron?",
        "The chemical symbol for iron is Fe.",
    ),
    (
        "What is the pH of a neutral aqueous solution at 25 degrees Celsius?",
        "A neutral aqueous solution has pH 7 at 25 degrees Celsius.",
    ),
    (
        "What does DNA stand for?",
        "DNA stands for deoxyribonucleic acid.",
    ),
    (
        "What does RNA stand for?",
        "RNA stands for ribonucleic acid.",
    ),
    (
        "Which organelle is commonly called the powerhouse of the cell?",
        "The mitochondrion is commonly called the powerhouse of the cell because it produces much of the cell's ATP.",
    ),
    (
        "What is the basic unit of heredity?",
        "The gene is the basic unit of heredity in living organisms.",
    ),
    (
        "What process do plants use to convert light energy into chemical energy?",
        "Photosynthesis converts light energy into chemical energy stored in sugars.",
    ),
    (
        "What gas do plants take in during photosynthesis?",
        "Plants take in carbon dioxide during photosynthesis and release oxygen.",
    ),
    (
        "What is the freezing point of water at standard atmospheric pressure?",
        "At standard atmospheric pressure, pure water freezes at 0 degrees Celsius (273.15 kelvin).",
    ),
    (
        "What is the boiling point of water at standard atmospheric pressure?",
        "At standard atmospheric pressure, pure water boils at 100 degrees Celsius (373.15 kelvin).",
    ),
    (
        "Which planet is third from the Sun?",
        "Earth is the third planet from the Sun.",
    ),
    (
        "Which planet is the largest in the Solar System?",
        "Jupiter is the largest planet in the Solar System.",
    ),
    (
        "Which planet is known for its prominent ring system?",
        "Saturn is known for its prominent ring system.",
    ),
    (
        "What force keeps planets in orbit around the Sun?",
        "Gravity keeps planets in orbit around the Sun.",
    ),
    (
        "What is the Moon's effect that raises and lowers ocean tides on Earth?",
        "The Moon's gravitational pull is the main cause of ocean tides on Earth.",
    ),
    (
        "What is the chemical formula for carbon dioxide?",
        "Carbon dioxide has the formula CO2.",
    ),
    (
        "What is the chemical formula for table salt (sodium chloride)?",
        "Sodium chloride has the formula NaCl.",
    ),
    (
        "What is the most abundant gas in Earth's atmosphere?",
        "Nitrogen is the most abundant gas in Earth's atmosphere.",
    ),
    (
        "What is the second most abundant gas in Earth's atmosphere?",
        "Oxygen is the second most abundant gas in Earth's atmosphere.",
    ),
    (
        "What is the powerhouse molecule that cells use for immediate energy?",
        "ATP (adenosine triphosphate) is the molecule cells commonly use to transfer immediate energy.",
    ),
    (
        "What is the process by which a liquid becomes a gas?",
        "Evaporation (or vaporization) is the process by which a liquid becomes a gas.",
    ),
    (
        "What is the process by which a gas becomes a liquid?",
        "Condensation is the process by which a gas becomes a liquid.",
    ),
    (
        "What is the process by which a solid becomes a liquid?",
        "Melting (fusion) is the process by which a solid becomes a liquid.",
    ),
    (
        "What is the process by which a liquid becomes a solid?",
        "Freezing (solidification) is the process by which a liquid becomes a solid.",
    ),
    (
        "What is a chemical reaction that releases heat called?",
        "An exothermic reaction releases heat to its surroundings.",
    ),
    (
        "What is a chemical reaction that absorbs heat called?",
        "An endothermic reaction absorbs heat from its surroundings.",
    ),
    (
        "What is the smallest unit of an element that retains its chemical properties?",
        "The atom is the smallest unit of an element that retains its chemical properties.",
    ),
    (
        "What particle in an atom has a positive electric charge?",
        "The proton has a positive electric charge.",
    ),
    (
        "What particle in an atom has a negative electric charge?",
        "The electron has a negative electric charge.",
    ),
    (
        "What particle in an atom has no electric charge?",
        "The neutron has no electric charge.",
    ),
    (
        "What is the central part of an atom called?",
        "The nucleus is the central part of an atom and contains protons and neutrons.",
    ),
    (
        "What type of wave is sound in air?",
        "Sound in air is a longitudinal mechanical wave.",
    ),
    (
        "What type of wave is light?",
        "Light is an electromagnetic wave.",
    ),
    (
        "What property of a wave is measured in hertz?",
        "Frequency is measured in hertz.",
    ),
    (
        "What property of a wave is the distance between two consecutive crests?",
        "Wavelength is the distance between two consecutive crests.",
    ),
    (
        "What is the law that says energy cannot be created or destroyed?",
        "The law of conservation of energy says energy cannot be created or destroyed, only transferred or transformed.",
    ),
    (
        "What is the force that opposes motion between surfaces in contact?",
        "Friction is the force that opposes motion between surfaces in contact.",
    ),
    (
        "What is the acceleration due to gravity near Earth's surface approximately?",
        "Near Earth's surface, gravitational acceleration is approximately 9.8 meters per second squared.",
    ),
    (
        "What is the formula relating force, mass, and acceleration?",
        "Newton's second law is F = m * a, where F is net force, m is mass, and a is acceleration.",
    ),
    (
        "What is the formula for density?",
        "Density equals mass divided by volume, often written rho = m / V.",
    ),
    (
        "What is the formula for average speed?",
        "Average speed equals total distance divided by total time, v = d / t.",
    ),
    (
        "What is the formula for kinetic energy?",
        "Kinetic energy is KE = (1/2) * m * v^2 for mass m and speed v.",
    ),
    (
        "What is the formula for gravitational potential energy near Earth's surface?",
        "Near Earth's surface, gravitational potential energy is U = m * g * h.",
    ),
    (
        "What is the formula for electrical power using current and voltage?",
        "Electrical power is P = V * I, where V is voltage and I is current.",
    ),
    (
        "What is Ohm's law?",
        "Ohm's law states V = I * R, relating voltage V, current I, and resistance R.",
    ),
    (
        "What is the SI unit of mass?",
        "The kilogram (kg) is the SI unit of mass.",
    ),
    (
        "What is the SI unit of length?",
        "The meter (m) is the SI unit of length.",
    ),
    (
        "What is the SI unit of time?",
        "The second (s) is the SI unit of time.",
    ),
    (
        "What is the SI unit of thermodynamic temperature?",
        "The kelvin (K) is the SI unit of thermodynamic temperature.",
    ),
    (
        "What is the SI unit of electric charge?",
        "The coulomb (C) is the SI unit of electric charge.",
    ),
    (
        "What is an ecosystem?",
        "An ecosystem is a community of living organisms interacting with their nonliving environment.",
    ),
    (
        "What is a food chain?",
        "A food chain is a sequence of organisms through which energy and nutrients pass as one organism eats another.",
    ),
    (
        "What is biodiversity?",
        "Biodiversity is the variety of living species and ecosystems in a given area.",
    ),
    (
        "What is the main energy source for Earth's climate and weather?",
        "The Sun is the main external energy source driving Earth's climate and weather.",
    ),
];

pub(super) fn variant(variant: usize, rng: &mut Rng) -> Option<Content> {
    match variant % FAMILIES {
        0 => {
            let m = rr(rng, 2, 30);
            let a = rr(rng, 2, 15);
            let f = m * a;
            Some(qa(
                "physics_force",
                "easy",
                format!("A mass of {m} kg accelerates at {a} m/s^2. Using F = m * a, what is the net force in newtons?"),
                format!("{f} N"),
                Some(format!("F = m * a = {m} * {a} = {f} N.")),
            ))
        }
        1 => {
            let t = rr(rng, 2, 12);
            let v = rr(rng, 2, 25);
            let d = v * t;
            Some(qa(
                "physics_speed",
                "easy",
                format!("An object travels {d} meters in {t} seconds at constant speed. What is its speed in m/s?"),
                format!("{v} m/s"),
                Some(format!("speed = distance / time = {d} / {t} = {v} m/s.")),
            ))
        }
        2 => {
            let m = rr(rng, 2, 25);
            let v = rr(rng, 1, 12) * 2;
            let ke = m * v * v / 2;
            Some(qa(
                "physics_kinetic_energy",
                "medium",
                format!("A mass of {m} kg moves at {v} m/s. Using KE = 1/2 * m * v^2, what is its kinetic energy in joules?"),
                format!("{ke} J"),
                Some(format!("KE = (1/2) * {m} * {v}^2 = (1/2) * {m} * {} = {ke} J.", v * v)),
            ))
        }
        3 => {
            let i = rr(rng, 1, 15);
            let r = rr(rng, 2, 50);
            let v = i * r;
            Some(qa(
                "physics_ohm",
                "easy",
                format!("A resistor has current {i} A and resistance {r} ohms. Using V = I * R, what is the voltage in volts?"),
                format!("{v} V"),
                Some(format!("V = I * R = {i} * {r} = {v} V.")),
            ))
        }
        4 => {
            let molar = rr(rng, 2, 24) * 2;
            let moles = rr(rng, 1, 15);
            let mass = molar * moles;
            Some(qa(
                "chemistry_moles",
                "medium",
                format!("Given a substance with molar mass {molar} g/mol, how many moles are in {mass} g? Use n = mass / molar_mass."),
                format!("{moles} mol"),
                Some(format!("n = mass / molar_mass = {mass} / {molar} = {moles} mol.")),
            ))
        }
        5 => {
            let volume = rr(rng, 2, 18);
            let density = rr(rng, 1, 12);
            let mass = volume * density;
            Some(qa(
                "science_density",
                "medium",
                format!("A sample has mass {mass} g and volume {volume} cm^3. Using density = mass / volume, what is its density in g/cm^3?"),
                format!("{density} g/cm^3"),
                Some(format!("density = {mass} / {volume} = {density} g/cm^3.")),
            ))
        }
        6 => {
            let m = rr(rng, 2, 20);
            let h = rr(rng, 2, 15);
            let u = m * 10 * h;
            Some(qa(
                "physics_potential_energy",
                "medium",
                format!("A mass of {m} kg is lifted to a height of {h} m. Using g = 10 m/s^2 and U = m * g * h, what is its gravitational potential energy in joules?"),
                format!("{u} J"),
                Some(format!("U = m * g * h = {m} * 10 * {h} = {u} J.")),
            ))
        }
        7 => {
            let f = rr(rng, 2, 40);
            let d = rr(rng, 2, 20);
            let w = f * d;
            Some(qa(
                "physics_work",
                "easy",
                format!("A constant force of {f} N moves an object {d} meters in the direction of the force. Using W = F * d, how much work is done in joules?"),
                format!("{w} J"),
                Some(format!("W = F * d = {f} * {d} = {w} J.")),
            ))
        }
        8 => {
            let t = rr(rng, 2, 12);
            let p = rr(rng, 5, 100);
            let w = p * t;
            Some(qa(
                "physics_power",
                "medium",
                format!("A motor does {w} joules of work in {t} seconds. Using P = W / t, what is its power in watts?"),
                format!("{p} W"),
                Some(format!("P = W / t = {w} / {t} = {p} W.")),
            ))
        }
        9 => {
            let a = rr(rng, 2, 15);
            let p = rr(rng, 5, 120);
            let f = p * a;
            Some(qa(
                "physics_pressure",
                "medium",
                format!("A force of {f} N acts on an area of {a} m^2. Using pressure = force / area, what is the pressure in pascals?"),
                format!("{p} Pa"),
                Some(format!("pressure = {f} / {a} = {p} Pa.")),
            ))
        }
        10 => {
            let c2 = rr(rng, 1, 12);
            let k = rr(rng, 2, 8);
            let m = rr(rng, 1, 12);
            let c1 = c2 * k;
            let v1 = k * m;
            let v2 = m;
            Some(qa(
                "chemistry_dilution",
                "hard",
                format!("Using C1 * V1 = C2 * V2, find V2 when C1 = {c1} M, V1 = {v1} L, and C2 = {c2} M. Give the answer in liters."),
                format!("{v2} L"),
                Some(format!("V2 = C1 * V1 / C2 = {c1} * {v1} / {c2} = {v2} L.")),
            ))
        }
        11 => {
            let n = rr(rng, 1, 10);
            let t = rr(rng, 2, 20);
            let numerator = n * 8 * t;
            let mut divisors = Vec::new();
            for d in 1..=numerator {
                if numerator % d == 0 {
                    divisors.push(d);
                }
            }
            let v = divisors[rng.gen_range(divisors.len())];
            let p = numerator / v;
            Some(qa(
                "chemistry_ideal_gas",
                "hard",
                format!("Using the ideal gas law P = nRT / V with R = 8 J/(mol*K), find P in pascals when n = {n} mol, T = {t} K, and V = {v} m^3."),
                format!("{p} Pa"),
                Some(format!("P = nRT / V = {n} * 8 * {t} / {v} = {p} Pa.")),
            ))
        }
        12 => {
            let start = rr(rng, 2, 16) * 8;
            let half_life = rr(rng, 2, 12);
            let cycles = rr(rng, 1, 4);
            let elapsed = half_life * cycles;
            let remaining = start / (1i64 << cycles);
            Some(qa(
                "physics_half_life",
                "medium",
                format!("A sample starts with {start} mg of a substance whose half-life is {half_life} hours. How many mg remain after {elapsed} hours?"),
                format!("{remaining} mg"),
                Some(format!(
                    "{elapsed} hours is {cycles} half-lives, so the remaining mass is {start} / 2^{cycles} = {remaining} mg."
                )),
            ))
        }
        13 => {
            let c = rr(rng, 1, 50);
            let d = rr(rng, 1, 4);
            let volume = 500 * d;
            let mass = c * d;
            let conc = 2 * c;
            let volume_l = volume as f64 / 1000.0;
            Some(qa(
                "chemistry_concentration",
                "medium",
                format!("A solution contains {mass} g of solute in {volume} mL of solution. What is the concentration in g/L?"),
                format!("{conc} g/L"),
                Some(format!(
                    "{volume} mL = {volume_l} L, so concentration = {mass} g / {volume_l} L = {conc} g/L."
                )),
            ))
        }
        14 => {
            let freq = rr(rng, 2, 40);
            let wavelength = rr(rng, 2, 15);
            let speed = freq * wavelength;
            Some(qa(
                "physics_wave_speed",
                "medium",
                format!("A wave has frequency {freq} Hz and wavelength {wavelength} m. Using v = f * lambda, what is its speed in m/s?"),
                format!("{speed} m/s"),
                Some(format!("v = f * lambda = {freq} * {wavelength} = {speed} m/s.")),
            ))
        }
        15 => {
            let m = rr(rng, 1, 10);
            let c = rr(rng, 2, 6);
            let delta = rr(rng, 2, 20);
            let q = m * c * delta;
            Some(qa(
                "physics_specific_heat",
                "medium",
                format!("A mass of {m} kg of a material with specific heat {c} J/(kg*K) is heated by {delta} K. Using Q = m * c * deltaT, how much heat is absorbed in joules?"),
                format!("{q} J"),
                Some(format!("Q = m * c * deltaT = {m} * {c} * {delta} = {q} J.")),
            ))
        }
        16 => {
            let producer = rr(rng, 2, 30) * 10000;
            let levels = rr(rng, 2, 4);
            let available = producer / 10i64.pow(levels as u32);
            Some(qa(
                "biology_trophic_energy",
                "hard",
                format!("In a food chain, assume each trophic level transfers 10% of its energy to the next level. If producers contain {producer} J, how much energy reaches trophic level {}?", levels + 1),
                format!("{available} J"),
                Some(format!(
                    "Each of the {levels} transfers multiplies energy by 0.1, so {producer} / 10^{levels} = {available} J."
                )),
            ))
        }
        17 => {
            let parents = ["AA", "Aa", "aa"];
            let traits = [
                "pea plant height",
                "flower color",
                "seed shape",
                "pod color",
            ];
            let trait_name = traits[rng.gen_range(traits.len())];
            let p1 = parents[rng.gen_range(3)];
            let p2 = parents[rng.gen_range(3)];
            let alleles = |g: &str| -> Vec<char> { g.chars().collect() };
            let a = alleles(p1);
            let b = alleles(p2);
            let mut combos = Vec::new();
            for x in &a {
                for y in &b {
                    let mut pair = vec![*x, *y];
                    pair.sort_unstable_by_key(|c| if *c == 'A' { 0 } else { 1 });
                    combos.push(pair.into_iter().collect::<String>());
                }
            }
            let recessive = combos.iter().filter(|g| *g == "aa").count();
            let total = combos.len() as i64;
            let frac = if recessive == 0 {
                "0".to_string()
            } else if recessive == total as usize {
                "1".to_string()
            } else if total == 4 {
                format!("{}/4", recessive)
            } else {
                format!("{recessive}/{total}")
            };
            Some(qa(
                "biology_punnett_probability",
                "hard",
                format!(
                    "In a simple Mendelian cross for {trait_name}, parent 1 has genotype {p1} and parent 2 has genotype {p2}. Allele A is dominant and allele a is recessive. Assuming independent assortment, what fraction of offspring are expected to show the recessive phenotype (aa)?"
                ),
                frac.clone(),
                Some(format!(
                    "The four equally likely allele combinations are {}. Of these, {recessive} are aa, giving probability {frac}.",
                    combos.join(", ")
                )),
            ))
        }
        18 => {
            let (q, a) = CURATED_FACTS[rng.gen_range(CURATED_FACTS.len())];
            Some(curated_qa("curated_science_fact", "easy", q, a))
        }
        _ => None,
    }
}
