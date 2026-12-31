//! 0z command line interface.
mod cmd;

use std::process::ExitCode;

const HELP: &str = "\
0z — Synthetic Intelligence CLI

USAGE:
    0z <command> [args]

COMMANDS:
    inspect <file.0z>   print header + tensors of a .0z model file
    chat                interactive chat (--random or --model)
    generate            raw completion (--random or --model)
    tokenize            BPE tokenize text (--train / --vocab)
    convert             create a .0z file from random weights
    dataset             generate/tokenize/validate/inspect original datasets
    train               CPU training loop (--config, --data/--steps/--epochs, --save)
    train-gpu           CUDA training loop via zero-gpu kernels (--config, --device)
    serve               serve this model over HTTP API + Web UI (optional API key)
    evaluate            eval loss/perplexity + generation quality on dataset splits
    bench               measure single-stream prefill/decode throughput (JSON report)
    swe-bench           executable SWE benchmark against a live HTTP server
    econ                cluster economics + P:D split from a bench report
    gpu                 show CUDA build status and device information
    help                show this help

Run `0z <command> --help` (or with bad args) for command usage.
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
        "dataset" => cmd::dataset::run(rest),
        "train" => cmd::train::run(rest),
        "train-gpu" => cmd::train_gpu::run(rest),
        "serve" => cmd::serve::run(rest),
        "evaluate" => cmd::evaluate::run(rest),
        "gpu" => cmd::gpu::run(rest),
        "bench" => cmd::bench::run(rest),
        "swe-bench" => cmd::swebench::run(rest),
        "econ" => cmd::econ::run(rest),
        other => {
            eprintln!("unknown command: {other}\n");
            print!("{HELP}");
            2
        }
    };
    ExitCode::from(code as u8)
}
