//! 0z command line interface.
mod cmd;

use std::process::ExitCode;

const HELP: &str = "\
0z — Synthetic Intelligence CLI

USAGE:
    0z <command> [args]

COMMANDS:
    inspect <file.0z>   print header + tensors of a .0z model file
    chat                chat with a model (P1)
    generate            raw completion (P1)
    tokenize            BPE tokenize text (P1)
    convert             convert / quantize weights (P5)
    train               launch training (P2/P3)
    help                show this help
";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first() else {
        print!("{HELP}");
        return ExitCode::SUCCESS;
    };
    let rest = &args[1..];
    let code = match cmd.as_str() {
        "help" | "--help" | "-h" => {
            print!("{HELP}");
            0
        }
        "inspect" => cmd::inspect::run(rest),
        "chat" => cmd::chat::run(rest),
        "generate" => cmd::generate::run(rest),
        "tokenize" => cmd::tokenize::run(rest),
        "convert" => cmd::convert::run(rest),
        "train" => cmd::train::run(rest),
        other => {
            eprintln!("unknown command: {other}\n");
            print!("{HELP}");
            2
        }
    };
    ExitCode::from(code as u8)
}
