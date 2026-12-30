//! `0z inspect <file.0z>` — print format header + tensor summary.
use zero_format::ModelFile;

pub fn run(args: &[String]) -> i32 {
    let Some(path) = args.first() else {
        eprintln!("usage: 0z inspect <file.0z>");
        return 2;
    };
    match ModelFile::open(path) {
        Ok(f) => {
            println!("0z model file: {path}");
            println!("format version: {}", f.version);
            println!("config bytes: {}", f.config.len());
            println!("tensors: {}", f.tensors.len());
            println!("data bytes: {}", f.data_len());
            let mut total: u64 = 0;
            for t in &f.tensors {
                total += t.nbytes;
                println!(
                    "  {:<40} {:<5} {:?} nbytes={} group={}",
                    t.name,
                    t.dtype.name(),
                    t.shape,
                    t.nbytes,
                    t.group_size
                );
            }
            println!("payload total: {total}");
            0
        }
        Err(e) => {
            eprintln!("error: {e}");
            1
        }
    }
}
