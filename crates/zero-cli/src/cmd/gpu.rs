//! `0z gpu` — show CUDA build status and enumerate devices.

use zero_gpu::{device_count, CudaDevice};

pub fn run(_args: &[String]) -> i32 {
    match device_count() {
        Ok(count) => {
            println!("CUDA build: enabled");
            println!("CUDA devices: {count}");
            let mut failed = false;
            for i in 0..count {
                match CudaDevice::open(i) {
                    Ok(dev) => {
                        let info = dev.info();
                        let gib = |bytes: usize| bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                        let mem = match dev.memory_info() {
                            Ok((free, total)) => {
                                format!("free {:.2} GiB / total {:.2} GiB", gib(free), gib(total))
                            }
                            Err(e) => format!("memory query failed: {e}"),
                        };
                        println!(
                            "  [{}] {}  total_mem={:.2} GiB  driver_api={}  {mem}",
                            info.ordinal,
                            info.name,
                            gib(info.total_memory),
                            info.driver_version
                        );
                    }
                    Err(e) => {
                        eprintln!("  [{i}] open failed: {e}");
                        failed = true;
                    }
                }
            }
            if failed {
                1
            } else {
                0
            }
        }
        Err(e) => {
            eprintln!("GPU unavailable: {e}");
            1
        }
    }
}
