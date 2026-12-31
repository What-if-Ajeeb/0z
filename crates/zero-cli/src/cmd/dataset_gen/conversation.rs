use zero_core::Rng;

use super::{assistant, assistant_r, curated_qa, multi, pick, pick_names, qa, rr, user, Content};

pub(super) const FAMILIES: usize = 15;

fn concept_explanations() -> [(&'static str, &'static str, &'static str); 20] {
    [
        (
            "a fraction",
            "A fraction describes equal parts of a whole: the bottom number says how many equal parts there are, and the top number says how many parts you have. For example, 3/4 means three of four equal pieces.",
            "A fraction is a ratio a/b with b nonzero; equivalent fractions arise by multiplying numerator and denominator by the same nonzero factor, and operations require a common denominator.",
        ),
        (
            "a percentage",
            "A percentage is a way of writing a number as parts out of 100. So 25% means 25/100, or one quarter, and to find 25% of 80 you multiply 80 by 0.25 to get 20.",
            "A percentage is a dimensionless ratio expressed as a value times 100; converting p% to a fraction uses p/100, and percentage change is (new - old) / old * 100%.",
        ),
        (
            "the mean and median",
            "The mean is the sum of the values divided by how many values there are, so it is an average. The median is the middle value after sorting; if there is an even number of values, it is the average of the two middle ones.",
            "The arithmetic mean is (sum x_i)/n and is sensitive to outliers; the median is the 50th percentile, robust to outliers, and requires sorting the sample.",
        ),
        (
            "a variable in programming",
            "A variable is a name that refers to a value you can store, read, and later change. In Python, `score = 10` binds the name `score` to the number 10.",
            "A variable is a named binding in a scope; its behavior depends on mutability and type. Reassignment changes the binding, while shared references can observe mutations to the same value.",
        ),
        (
            "a loop in programming",
            "A loop repeats a block of code. A `for` loop usually runs once for each item in a sequence, while a `while` loop repeats as long as its condition remains true.",
            "A loop is a control-flow construct with an initialization, condition, and update (or an iterator); correctness requires a terminating progress measure and an invariant that holds before and after each iteration.",
        ),
        (
            "a function in programming",
            "A function is a reusable named block of code that takes inputs, called arguments, and can return an output. Calling the function runs its body with those inputs.",
            "A function maps parameter values to a return value (or unit); it has a signature, a local scope, and must satisfy its contract for all valid inputs. Pure functions avoid observable side effects.",
        ),
        (
            "recursion",
            "Recursion is when a function solves a problem by calling itself on a smaller case. Every recursive function needs a base case that stops the calls and a recursive step that moves toward it.",
            "Recursion expresses a function in terms of smaller instances; termination follows from a well-founded measure decreasing on each call, and the call stack depth bounds recursion depth.",
        ),
        (
            "a list in Python",
            "A Python list is an ordered, mutable collection that can hold items of different types. You can append, remove, index, and slice it, and its order is preserved.",
            "A Python list is a mutable, dynamically sized sequence stored as an array of object references; indexing is O(1), appending is amortized O(1), and slicing creates a shallow copy.",
        ),
        (
            "a dictionary in Python",
            "A Python dictionary stores key-value pairs. You look up a value by its key, like a phone book maps a name to a number, and each key in a dictionary must be unique.",
            "A Python dict is a hash table mapping hashable keys to values; average lookup, insertion, and deletion are O(1), and iteration preserves insertion order in Python 3.7+.",
        ),
        (
            "ownership in Rust",
            "In Rust, every value has one owner at a time. When the owner goes out of scope, the value is dropped, and moving a value transfers ownership to the new variable.",
            "Ownership is Rust's compile-time resource discipline: each value has a single owner, moves transfer it, Drop runs when the owner dies, and references are checked by lifetimes for validity and aliasing.",
        ),
        (
            "borrowing in Rust",
            "Borrowing lets code use a value without taking ownership. You can have many shared references `&T`, or one mutable reference `&mut T` at a time, so data races are prevented at compile time.",
            "Borrowing creates references with lifetimes: at any point a value may have either any number of shared `&T` borrows or exactly one mutable `&mut T` borrow, preventing aliasing mutation and use-after-free.",
        ),
        (
            "a `Result` in Rust",
            "`Result<T, E>` represents an operation that can succeed with `Ok(T)` or fail with `Err(E)`. You handle both cases with `match`, `unwrap_or`, or the `?` operator instead of ignoring errors.",
            "`Result<T, E>` is a tagged union for recoverable errors; combinators propagate or transform it, and `?` returns early on `Err` after converting the error type via `From`.",
        ),
        (
            "photosynthesis",
            "Photosynthesis is how plants use sunlight to make chemical energy. They take in carbon dioxide and water and produce sugars and oxygen, which is why plants are called producers.",
            "Photosynthesis converts light energy into chemical energy in chloroplasts: light-dependent reactions generate ATP and NADPH, which the Calvin cycle uses to fix CO2 into carbohydrates.",
        ),
        (
            "density",
            "Density tells you how much mass is packed into a volume. It is mass divided by volume, so a block with more mass in the same space has higher density.",
            "Density rho = m/V is an intensive property; for a homogeneous substance it does not depend on sample size, and SI units are kg/m^3 (1 g/cm^3 = 1000 kg/m^3).",
        ),
        (
            "force",
            "A force is a push or a pull that can change an object's motion or shape. Newton's second law says net force equals mass times acceleration, F = m * a.",
            "Force is a vector quantity measured in newtons; Newton's second law is F_net = dp/dt = m*a for constant mass, and forces obey vector addition and Newton's third-law pairs.",
        ),
        (
            "a hypothesis",
            "A hypothesis is a testable proposed explanation for an observation. A good one makes a prediction that can be checked with an experiment, which may support or refute it.",
            "A scientific hypothesis is a falsifiable, testable statement; experiments manipulate independent variables and control confounds to test predictions against observations.",
        ),
        (
            "a prime number",
            "A prime number is an integer greater than 1 whose only positive divisors are 1 and itself. For example, 7 is prime, but 8 is not because 2 and 4 divide it.",
            "A prime p > 1 has exactly two positive divisors; by the fundamental theorem of arithmetic every integer greater than 1 factors uniquely into primes up to order.",
        ),
        (
            "a ratio",
            "A ratio compares two quantities, like 3:2 meaning three parts to two parts. If 10 sweets are shared in the ratio 3:2, there are 5 parts total, so each part is 2 sweets.",
            "A ratio a:b represents the quotient a/b between quantities; scaling by a common factor preserves the ratio, and dividing a total T in a:b uses T * a/(a+b) and T * b/(a+b).",
        ),
        (
            "a probability",
            "Probability measures how likely an event is, on a scale from 0 (impossible) to 1 (certain). For equally likely outcomes, it is the number of favorable outcomes divided by the total number of outcomes.",
            "Probability is a measure P on a sample space with P(all)=1; for equally likely finite outcomes P(A)=|A|/|Omega|, and conditional probability is P(A|B)=P(A and B)/P(B).",
        ),
        (
            "the scientific method",
            "The scientific method is a cycle of asking a question, forming a hypothesis, testing it with observations or experiments, analyzing results, and revising the explanation. Results should be repeatable and honestly reported.",
            "The scientific method is an iterative empirical process: observation, question, falsifiable hypothesis, controlled experiment or measurement, analysis with uncertainty, peer scrutiny, and revision.",
        ),
    ]
}

pub(super) fn variant(variant: usize, rng: &mut Rng) -> Option<Content> {
    match variant % FAMILIES {
        0 => {
            let names = pick_names(rng, 1);
            let subjects = [
                "a math exam",
                "a Python quiz",
                "a Rust project",
                "a physics test",
                "a chemistry review",
                "a reasoning test",
                "a programming interview",
                "a study plan",
                "a writing assignment",
                "a data-science course",
            ];
            let subject = pick(rng, &subjects);
            let greeting = pick(
                rng,
                &["Hi", "Hello", "Hey there", "Good morning", "Good evening"],
            );
            Some(qa(
                "greeting_capabilities",
                "easy",
                format!(
                    "{greeting}, I'm {}. I'm preparing for {subject}. What can you help me with?",
                    names[0]
                ),
                format!(
                    "Hello {}! For {subject}, I can help you break problems into steps, check calculations, explain or debug Python and Rust code, summarize notes, and build a practice plan. Tell me what you want to start with.",
                    names[0]
                ),
                None,
            ))
        }
        1 => {
            let subject = pick(
                rng,
                &[
                    "algebra",
                    "geometry",
                    "Python basics",
                    "Rust ownership",
                    "physics mechanics",
                    "chemistry",
                    "logical reasoning",
                    "data structures",
                    "technical writing",
                    "probability",
                    "fractions and percentages",
                    "study skills",
                ],
            );
            let days = rr(rng, 3, 6);
            let minutes = rr(rng, 4, 12) * 5;
            let level = pick(rng, &["beginner", "intermediate", "exam-prep"]);
            let mut plan = format!(
                "{days}-day {level} plan for {subject} ({minutes} min/day, {} min total):\n",
                days * minutes
            );
            let activities = [
                "review one key idea",
                "two worked examples",
                "three practice problems",
                "recall key facts",
                "explain a concept aloud",
                "retry yesterday's error",
            ];
            for day in 1..=days {
                let activity = activities
                    [((day as usize) + rng.gen_range(activities.len())) % activities.len()];
                if minutes >= 30 {
                    plan.push_str(&format!(
                        "- Day {day}: 10 min review, {} min practice, 5 min quiz ({activity}).\n",
                        minutes - 15
                    ));
                } else {
                    plan.push_str(&format!(
                        "- Day {day}: 5 min review, {} min practice ({activity}).\n",
                        minutes - 5
                    ));
                }
            }
            plan.push_str("Keep a one-page error log.");
            Some(qa(
                "study_plan",
                "easy",
                format!(
                    "Create a {days}-day {level} study plan for {subject} with {minutes} minutes per day."
                ),
                plan,
                None,
            ))
        }
        2 => {
            let names = pick_names(rng, 2);
            let project = pick(
                rng,
                &[
                    "Atlas API",
                    "Cedar Cache",
                    "Harbor Sync",
                    "Nimbus Reader",
                    "Orbit Planner",
                    "Pixel Import",
                    "Relay Queue",
                    "Summit Search",
                    "Trail Tracker",
                ],
            );
            let completed = pick(
                rng,
                &[
                    "the query cache was implemented",
                    "the import parser was rewritten",
                    "the deployment pipeline was simplified",
                    "the session store was replaced",
                    "the report generator was optimized",
                    "the search index was rebuilt",
                ],
            );
            let metric = pick(
                rng,
                &[
                    "median latency",
                    "startup time",
                    "memory use",
                    "error rate",
                    "build time",
                ],
            );
            let old = rr(rng, 120, 900);
            let reduction = rr(rng, 15, 65);
            let new_val = old * (100 - reduction) / 100;
            let blocker = pick(
                rng,
                &[
                    "a flaky integration test",
                    "missing staging credentials",
                    "an unresolved schema migration",
                    "a dependency upgrade review",
                    "limited load-test capacity",
                ],
            );
            let next = pick(
                rng,
                &[
                    "run staging verification",
                    "merge the migration patch",
                    "collect baseline benchmarks",
                    "review the failing test",
                    "schedule a canary rollout",
                ],
            );
            let update = format!(
                "{project} update from {}: {completed}; {metric} improved from {old} ms to {new_val} ms. Blocker: {blocker}. Next: {} will {next}.",
                names[0], names[1]
            );
            Some(qa(
                "summarize_project_update",
                "medium",
                format!(
                    "Summarize this project update in two concise sentences, keeping the numbers, blocker, and next step:\n\n{update}"
                ),
                format!(
                    "{project}: {completed}, with {metric} down from {old} ms to {new_val} ms. Blocker: {blocker}; next, {} will {next}.",
                    names[1]
                ),
                None,
            ))
        }
        3 => {
            let names = pick_names(rng, 3);
            let topic = pick(
                rng,
                &[
                    "launch readiness",
                    "budget review",
                    "hiring plan",
                    "customer onboarding",
                    "documentation sprint",
                    "security checklist",
                    "release schedule",
                    "training program",
                ],
            );
            let decision = pick(
                rng,
                &[
                    "move the release to the following week",
                    "keep the current budget and add a review checkpoint",
                    "run a two-week pilot with five users",
                    "assign one owner to each checklist item",
                    "freeze new features until the tests pass",
                ],
            );
            let action = pick(
                rng,
                &[
                    "draft the updated checklist",
                    "confirm the budget numbers",
                    "schedule the follow-up review",
                    "collect feedback from the pilot group",
                    "prepare the status update",
                ],
            );
            let deadline = pick(
                rng,
                &["Monday", "Wednesday", "Friday", "next Tuesday", "the 15th"],
            );
            let notes = format!(
                "Meeting topic: {topic}\nAttendees: {}, {}, {}\nDecision: The team agreed to {decision}.\nAction item: {} will {action} by {deadline}.",
                names[0], names[1], names[2], names[0]
            );
            Some(qa(
                "summarize_meeting_notes",
                "medium",
                format!(
                    "Summarize the meeting notes below. List the decision, then the action item with its owner and deadline:\n\n{notes}"
                ),
                format!(
                    "Decision: The team agreed to {decision}.\nAction item: {} will {action} by {deadline}.",
                    names[0]
                ),
                None,
            ))
        }
        4 => {
            let program = pick(
                rng,
                &[
                    "Riverside Library",
                    "Green Park Club",
                    "Northside Community Center",
                    "Maple Street School",
                    "Lakeside Arts Group",
                    "Harbor Health Team",
                ],
            );
            let activity = pick(
                rng,
                &[
                    "weekend reading circles",
                    "beginner coding workshops",
                    "community garden sessions",
                    "repair cafes",
                    "walking groups",
                    "after-school tutoring",
                ],
            );
            let sessions = rr(rng, 4, 16);
            let attendees = rr(rng, 20, 240);
            let volunteers = rr(rng, 3, 30);
            let budget = rr(rng, 4, 40) * 100;
            let passage = format!(
                "{program} is running {sessions} {activity} this term. So far {attendees} people have signed up, and {volunteers} volunteers will support the sessions. The program has a budget of ${budget}."
            );
            Some(qa(
                "summarize_passage",
                "medium",
                format!(
                    "Summarize this passage in one sentence, including all four numbers:\n\n{passage}"
                ),
                format!(
                    "{program} is offering {sessions} {activity} with {attendees} sign-ups, {volunteers} volunteers, and a ${budget} budget."
                ),
                None,
            ))
        }
        5 => {
            let concepts = concept_explanations();
            let idx = rng.gen_range(concepts.len());
            let (concept, beginner, exam) = concepts[idx];
            let level = pick(
                rng,
                &[
                    "a beginner",
                    "a student preparing for an exam",
                    "a quick interview review",
                ],
            );
            let explanation = if level == "a beginner" {
                beginner
            } else {
                exam
            };
            Some(curated_qa(
                "explain_concept",
                "medium",
                format!("Explain {concept} to {level} in two or three clear sentences."),
                explanation,
            ))
        }
        6 => {
            let names = pick_names(rng, 2);
            let reasons = [
                ("a deadline extension", "extension", "Friday"),
                ("a meeting reschedule", "reschedule", "Thursday afternoon"),
                ("a day of leave", "leave", "next Monday"),
                ("a project update", "update", "the end of the week"),
            ];
            let reason = reasons[rng.gen_range(reasons.len())];
            let recipient = pick(
                rng,
                &["Prof. Rahman", "Ms. Chen", "the project lead", "the team"],
            );
            let casual = format!(
                "Hey {}, I can't make the original plan for {}. Can we push it to {}? Thanks, {}",
                recipient, reason.0, reason.2, names[0]
            );
            Some(qa(
                "rewrite_email_formal",
                "medium",
                format!(
                    "Rewrite the following casual message as a short, polite professional email. Include a subject line:\n\n{casual}"
                ),
                format!(
                    "Subject: Request for {}\n\nDear {},\n\nI am writing to request {} regarding {}. Would it be possible to move this to {}? Thank you for your understanding.\n\nBest regards,\n{}",
                    reason.0, recipient, reason.1, reason.0, reason.2, names[0]
                ),
                None,
            ))
        }
        7 => {
            let event = pick(
                rng,
                &[
                    "Community Science Fair",
                    "Rust Study Meetup",
                    "Campus Book Exchange",
                    "Neighborhood Cleanup",
                    "Career Skills Workshop",
                    "Volunteer Orientation",
                    "Student Art Show",
                ],
            );
            let month = pick(
                rng,
                &[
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
                ],
            );
            let day = rr(rng, 1, 28);
            let hour = rr(rng, 9, 18);
            let minute = pick(rng, &["00", "15", "30", "45"]);
            let location = pick(
                rng,
                &[
                    "Room 204, Main Hall",
                    "East Library, Floor 2",
                    "Community Center Gym",
                    "North Campus Auditorium",
                    "Room B12, Science Block",
                ],
            );
            let organizer = pick_names(rng, 1)[0];
            let deadline_month = if month == "December" {
                "November"
            } else {
                month
            };
            let deadline_day = day.saturating_sub(rr(rng, 2, 7)).max(1);
            let notice = format!(
                "Join the {event} on {month} {day} at {hour}:{minute} in {location}. The event is organized by {organizer}. Registration closes on {deadline_month} {deadline_day}."
            );
            Some(qa(
                "extract_event_details",
                "easy",
                format!(
                    "Extract the event name, date, time, location, organizer, and registration deadline from this notice as a bullet list:\n\n{notice}"
                ),
                format!(
                    "- Event: {event}\n- Date: {month} {day}\n- Time: {hour}:{minute}\n- Location: {location}\n- Organizer: {organizer}\n- Registration deadline: {deadline_month} {deadline_day}"
                ),
                None,
            ))
        }
        8 => {
            let plan_a = pick(rng, &["Basic", "Starter", "Lite", "Home"]);
            let plan_b = pick(rng, &["Plus", "Pro", "Standard", "Team"]);
            let a_month = rr(rng, 5, 30);
            let b_month = a_month + rr(rng, 1, 20);
            let a_setup = rr(rng, 0, 40);
            let b_setup = rr(rng, 0, 10);
            let a_year = a_month * 12 + a_setup;
            let b_year = b_month * 12 + b_setup;
            let cheaper = if a_year <= b_year { plan_a } else { plan_b };
            Some(qa(
                "compare_options",
                "medium",
                format!(
                    "Compare two annual plans. Plan {plan_a} costs ${a_month} per month plus ${a_setup} one-time setup. Plan {plan_b} costs ${b_month} per month plus ${b_setup} one-time setup. What is each plan's first-year total, and which is cheaper?"
                ),
                format!(
                    "Plan {plan_a}: 12 * ${a_month} + ${a_setup} = ${a_year}. Plan {plan_b}: 12 * ${b_month} + ${b_setup} = ${b_year}. Plan {cheaper} costs less in the first year."
                ),
                None,
            ))
        }
        9 => {
            let names = pick_names(rng, 1);
            let income = rr(rng, 24, 80) * 50;
            let rent = rr(rng, 6, 20) * 50;
            let food = rr(rng, 3, 10) * 25;
            let transport = rr(rng, 2, 8) * 20;
            let expenses = rent + food + transport;
            let remaining = income - expenses;
            let goal = rr(rng, 20, 60) * 50;
            let status = if remaining >= goal {
                format!(
                    "meets the ${goal} savings goal with ${} to spare",
                    remaining - goal
                )
            } else {
                format!(
                    "falls ${} short of the ${goal} savings goal",
                    goal - remaining
                )
            };
            Some(qa(
                "budget_plan",
                "medium",
                format!(
                    "{} has monthly take-home pay of ${income}. Rent is ${rent}, groceries are ${food}, and transport is ${transport}. They want to save ${goal} per month. Calculate total expenses and remaining money, say whether the goal is met, and give one practical adjustment.",
                    names[0]
                ),
                format!(
                    "Total expenses are ${rent} + ${food} + ${transport} = ${expenses}. Remaining money is ${income} - ${expenses} = ${remaining}. This {status}. If more savings are needed, review the largest flexible expense or set an automatic transfer right after payday."
                ),
                None,
            ))
        }
        10 => {
            let names = pick_names(rng, 1);
            let x = rr(rng, -5, 10);
            let a = rr(rng, 2, 7);
            let b = rr(rng, -12, 15);
            let c = a * x + b;
            let k = rr(rng, 1, 4);
            let c2 = c + a * k;
            let x2 = x + k;
            let bterm = if b >= 0 {
                format!("+ {b}")
            } else {
                format!("- {}", -b)
            };
            let left = format!("{a}x {bterm}");
            Some(multi(
                "multi_turn_math_tutoring",
                "medium",
                vec![
                    user(format!(
                        "{} asks: how do I solve {left} = {c} for x?",
                        names[0]
                    )),
                    assistant(format!(
                        "Subtract {} from both sides to get {a}x = {}, then divide by {a}: x = {x}.",
                        b,
                        c - b
                    )),
                    user(format!(
                        "What if the right-hand side becomes {c2} instead? Show the updated solution."
                    )),
                    assistant_r(
                        format!("The new solution is x = {x2}."),
                        format!(
                            "Subtract {} from both sides: {a}x = {c2} - ({b}) = {}. Divide by {a}: x = {x2}.",
                            b,
                            c2 - b
                        ),
                    ),
                ],
            ))
        }
        11 => {
            let base_servings = rr(rng, 2, 5);
            let k1 = rr(rng, 2, 4);
            let mut k2 = rr(rng, 1, 5);
            if k2 == k1 {
                k2 += 1;
            }
            let p1 = base_servings * k1;
            let p2 = base_servings * k2;
            let flour = rr(rng, 2, 10) * 25;
            let milk = rr(rng, 2, 10) * 20;
            let sugar = rr(rng, 1, 5) * 10;
            Some(multi(
                "multi_turn_recipe_scale",
                "medium",
                vec![
                    user(format!(
                        "A recipe for {base_servings} servings uses {flour} g flour, {milk} ml milk, and {sugar} g sugar. How much of each ingredient is needed for {p1} servings?"
                    )),
                    assistant(format!(
                        "Multiply the recipe by {k1} (since {p1} / {base_servings} = {k1}): {} g flour, {} ml milk, and {} g sugar.",
                        flour * k1,
                        milk * k1,
                        sugar * k1
                    )),
                    user(format!(
                        "Now scale the original recipe to {p2} servings instead. Give the three quantities."
                    )),
                    assistant(format!(
                        "For {p2} servings the scale factor is {k2}: {} g flour, {} ml milk, and {} g sugar.",
                        flour * k2,
                        milk * k2,
                        sugar * k2
                    )),
                ],
            ))
        }
        12 => {
            let event = pick(
                rng,
                &[
                    "a book club meeting",
                    "a coding workshop",
                    "a study session",
                    "a community cleanup",
                    "a practice debate",
                ],
            );
            let day = pick(rng, &["Tuesday", "Thursday", "Saturday", "Sunday"]);
            let time = pick(rng, &["10:00", "14:00", "16:30", "18:00"]);
            let place = pick(
                rng,
                &["Room 3", "the library", "the community hall", "the lab"],
            );
            let deadline = pick(
                rng,
                &["Wednesday noon", "Friday evening", "tomorrow at 5 pm"],
            );
            Some(multi(
                "multi_turn_writing",
                "medium",
                vec![
                    user(format!(
                        "Write a short announcement inviting people to {event} on {day} at {time} in {place}."
                    )),
                    assistant(format!(
                        "Join us for {event} on {day} at {time} in {place}. Everyone is welcome — bring a friend and a notebook!"
                    )),
                    user(format!(
                        "Make it shorter and add an RSVP deadline of {deadline}."
                    )),
                    assistant(format!(
                        "{event}: {day}, {time}, {place}. RSVP by {deadline}."
                    )),
                ],
            ))
        }
        13 => {
            let names = pick_names(rng, 1);
            let places = [
                "the library",
                "the market",
                "the station",
                "the park",
                "the office",
                "the museum",
                "the cafe",
                "the campus",
                "the airport",
                "the stadium",
            ];
            let place = places[rng.gen_range(places.len())];
            let activities = [
                "like math problems",
                "like group projects",
                "like reading history",
                "like science labs",
                "like coding exercises",
                "like art class",
            ];
            let activity = activities[rng.gen_range(activities.len())];
            let (wrong, correct, rule) = match rng.gen_range(6) {
                0 => (
                    format!("{} don't {}.", names[0], activity),
                    format!("{} doesn't {}.", names[0], activity),
                    "A third-person singular subject takes does not (doesn't) + base verb.",
                ),
                1 => (
                    format!("{} go to {} yesterday.", names[0], place),
                    format!("{} went to {} yesterday.", names[0], place),
                    "The past tense of go is went, which is needed with yesterday.",
                ),
                2 => (
                    format!("{} bought a apple at {}.", names[0], place),
                    format!("{} bought an apple at {}.", names[0], place),
                    "Use an before a vowel sound such as apple.",
                ),
                3 => (
                    format!("{} didn't do nothing at {}.", names[0], place),
                    format!("{} didn't do anything at {}.", names[0], place),
                    "Avoid double negatives; use anything after didn't.",
                ),
                4 => (
                    format!("{} and me went to {}.", names[0], place),
                    format!("{} and I went to {}.", names[0], place),
                    "Use the subject pronoun I because the phrase is the subject of went.",
                ),
                _ => (
                    format!("{} put there book over their at {}.", names[0], place),
                    format!("{} put their book over there at {}.", names[0], place),
                    "Their shows possession; there refers to a place.",
                ),
            };
            Some(curated_qa(
                "grammar_correction",
                "medium",
                format!("Correct this sentence and explain the grammar rule:\n\n{wrong}"),
                format!("Corrected sentence: {correct}\nRule: {rule}"),
            ))
        }
        14 => {
            let days = rr(rng, 2, 10);
            let trip = pick(rng, &["camping", "beach", "city", "hiking", "conference"]);
            let weather = pick(rng, &["sunny", "rainy", "cold", "hot", "mixed"]);
            let mut items = vec!["water bottle", "phone charger", "toothbrush"];
            match weather {
                "sunny" | "hot" => items.push("sunscreen"),
                "rainy" => items.push("rain jacket"),
                "cold" => items.push("warm jacket"),
                _ => items.push("light jacket"),
            }
            match trip {
                "camping" => items.push("tent"),
                "beach" => items.push("towel"),
                "city" => items.push("transit card"),
                "hiking" => items.push("trail map"),
                _ => items.push("notebook"),
            }
            if days > 3 {
                items.push("laundry bag");
            } else {
                items.push("snack");
            }
            items.truncate(6);
            let answer = format!(
                "Packing list for a {days}-day {weather} {trip} trip:\n1. {}\n2. {}\n3. {}\n4. {}\n5. {}\n6. {}\nThese six items cover daily essentials, weather protection, and one activity-specific item, and they fit the requested count.",
                items[0], items[1], items[2], items[3], items[4], items[5]
            );
            Some(qa(
                "instruction_following_list",
                "easy",
                format!(
                    "Write a packing list for a {days}-day {trip} trip in {weather} weather. Include exactly 6 numbered items and one sentence explaining why they fit the trip."
                ),
                answer,
                None,
            ))
        }
        _ => None,
    }
}
