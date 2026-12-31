//! End-to-end data pipeline test: fetch (local files) -> extract -> clean ->
//! tok -> pack, using the actual CLI binaries and `.0zdata` shard parser.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use zero_data::record::DocReader;
use zero_format::DataShard;
use zero_tokenizer::BpeVocab;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "0z-data-pipeline-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn run(bin: &str, args: &[&str]) -> String {
    let out = Command::new(bin)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to run {bin}: {e}"));
    assert!(
        out.status.success(),
        "{bin} failed: status={:?}\nstdout={}\nstderr={}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn read_docs(path: &Path) -> Vec<String> {
    let f = fs::File::open(path).unwrap();
    DocReader::new(std::io::BufReader::new(f))
        .unwrap()
        .map(|r| r.unwrap())
        .collect()
}

#[test]
fn pipeline_binaries_produce_valid_shards() {
    let base = temp_dir("e2e");
    let raw = base.join("raw");
    fs::create_dir_all(&raw).unwrap();

    let english = "The quick brown fox jumps over the lazy dog near the river bank while birds sing in the morning light.";
    fs::write(raw.join("en.txt"), english).unwrap();
    fs::write(raw.join("dup.txt"), format!("  {english}\n")).unwrap();
    // Near-duplicate: change one word near the end (high Jaccard).
    fs::write(
        raw.join("near.txt"),
        "The quick brown fox jumps over the lazy dog near the river bank while birds sing in the morning night.",
    )
    .unwrap();
    fs::write(
        raw.join("page.html"),
        "<html><head><style>body { color: red; }</style><script>secret()</script></head><body><h1>HTML Page Title</h1><p>This is a useful paragraph about &amp; synthetic intelligence research with enough words.</p><!-- hidden --></body></html>",
    )
    .unwrap();
    fs::write(
        raw.join("bn.txt"),
        "আমি বাংলায় গান গাই। এটি একটি দীর্ঘ বাংলা অনুচ্ছেদ যাতে অনেক শব্দ রয়েছে এবং মাত্রা অক্ষুণ্ণ থাকে।",
    )
    .unwrap();
    fs::write(
        raw.join("hi.txt"),
        "यह हिन्दी में लिखा हुआ एक लंबा अनुच्छेद है जिसमें पर्याप्त शब्द और मात्राएँ सुरक्षित हैं।",
    )
    .unwrap();
    fs::write(
        raw.join("code.rs"),
        "fn main() { let value = compute(1, 2); println!(\"{}\", value + 3); }",
    )
    .unwrap();
    // Several more unique English docs so sharding/val split has material.
    for i in 0..12 {
        fs::write(
            raw.join(format!("extra_{i}.txt")),
            format!(
                "Document number {i} discusses topic {i} with unique vocabulary item{i} and several ordinary words for training."
            ),
        )
        .unwrap();
    }
    // Binary file must be skipped by extract.
    fs::write(raw.join("binary.bin"), [0u8, 1, 2, 3, 255]).unwrap();

    // fetch: stage local raw dir into a corpus dir via manifest.
    let manifest = base.join("manifest.txt");
    fs::write(&manifest, format!("{}\tstaged\n", raw.display())).unwrap();
    let staged = base.join("staged");
    let out = run(
        env!("CARGO_BIN_EXE_0z-data-fetch"),
        &[
            "--manifest",
            manifest.to_str().unwrap(),
            "--out",
            staged.to_str().unwrap(),
        ],
    );
    assert!(out.contains("fetch:"), "fetch output: {out}");
    assert!(staged.join("staged/en.txt").exists());

    // extract -> .0zdocs
    let docs = base.join("docs.0zdocs");
    let extracted = run(
        env!("CARGO_BIN_EXE_0z-data-extract"),
        &[
            "--input",
            staged.join("staged").to_str().unwrap(),
            "--out",
            docs.to_str().unwrap(),
        ],
    );
    assert!(extracted.contains("docs="), "extract output: {extracted}");
    assert!(read_docs(&docs).len() >= 17);

    // clean -> cleaned .0zdocs
    let cleaned = base.join("cleaned.0zdocs");
    let clean_out = run(
        env!("CARGO_BIN_EXE_0z-data-clean"),
        &[
            "--input",
            docs.to_str().unwrap(),
            "--out",
            cleaned.to_str().unwrap(),
            "--min-chars",
            "20",
            "--min-words",
            "3",
            "--near-threshold",
            "0.6",
        ],
    );
    assert!(clean_out.contains("clean:"), "clean output: {clean_out}");
    let kept = read_docs(&cleaned);
    assert!(kept.iter().any(|d| d.contains("বাংলা")));
    assert!(kept.iter().any(|d| d.contains("हिन्दी")));
    assert!(kept.iter().any(|d| d.contains("fn main()")));
    assert!(kept.iter().any(|d| d.contains("HTML Page Title")));
    assert!(!kept.iter().any(|d| d.contains("secret()")));
    assert!(!kept.iter().any(|d| d.contains("color: red")));
    // English doc kept exactly once (duplicate removed).
    assert_eq!(
        kept.iter()
            .filter(|d| d.contains("The quick brown fox"))
            .count(),
        1
    );

    // tok -> train/val shards
    let vocab_path = base.join("base.0ztok");
    BpeVocab::base().save(&vocab_path).unwrap();
    let shards_dir = base.join("shards");
    let tok_out = run(
        env!("CARGO_BIN_EXE_0z-data-tok"),
        &[
            "--input",
            cleaned.to_str().unwrap(),
            "--vocab",
            vocab_path.to_str().unwrap(),
            "--out",
            shards_dir.to_str().unwrap(),
            "--tokens-per-shard",
            "200",
            "--val-permille",
            "250",
        ],
    );
    assert!(tok_out.contains("tok:"), "tok output: {tok_out}");
    let train_files: Vec<PathBuf> = fs::read_dir(&shards_dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.starts_with("train-"))
                .unwrap_or(false)
        })
        .collect();
    assert!(!train_files.is_empty(), "expected at least one train shard");
    let vocab = BpeVocab::base();
    let mut total_train = 0u64;
    for f in &train_files {
        let sh = DataShard::parse(&fs::read(f).unwrap()).unwrap();
        assert_eq!(sh.vocab_size, vocab.len());
        assert!(sh.token_count > 0);
        for t in sh.tokens() {
            assert!(t < vocab.len());
        }
        total_train += sh.token_count;
    }
    assert!(total_train > 100);

    // pack: re-shard train shards into small fixed-size shards.
    let packed_dir = base.join("packed");
    let mut args: Vec<String> = vec![
        "--out-dir".into(),
        packed_dir.to_str().unwrap().into(),
        "--name".into(),
        "pack".into(),
        "--tokens-per-shard".into(),
        "64".into(),
    ];
    for f in &train_files {
        args.push(f.to_str().unwrap().into());
    }
    let arg_refs: Vec<&str> = args.iter().map(|s| s.as_str()).collect();
    let pack_out = run(env!("CARGO_BIN_EXE_0z-data-pack"), &arg_refs);
    assert!(pack_out.contains("pack:"), "pack output: {pack_out}");
    let mut packed_files: Vec<PathBuf> = fs::read_dir(&packed_dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    packed_files.sort();
    assert!(!packed_files.is_empty());
    let mut total_packed = 0u64;
    for (i, f) in packed_files.iter().enumerate() {
        let sh = DataShard::parse(&fs::read(f).unwrap()).unwrap();
        if i + 1 < packed_files.len() {
            assert_eq!(sh.token_count, 64);
        } else {
            assert!(sh.token_count >= 1 && sh.token_count <= 64);
        }
        total_packed += sh.token_count;
    }
    assert_eq!(total_packed, total_train);

    let _ = fs::remove_dir_all(&base);
}
