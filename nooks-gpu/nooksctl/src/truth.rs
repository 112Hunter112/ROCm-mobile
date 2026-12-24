//! The kernel's own accounting, used to check what the ledger missed.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// VRAM bytes and client id from one amdgpu fdinfo file; None for other files.
pub fn parse_fdinfo(text: &str) -> Option<(u64, u64)> {
    let mut client = None;
    let mut vram = None;
    let mut amdgpu = false;
    for line in text.lines() {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        let value = value.trim();
        match key {
            "drm-driver" => amdgpu = value == "amdgpu",
            "drm-client-id" => client = value.parse().ok(),
            // Sum of the buffers the process asked to have in VRAM. Unlike
            // drm-memory-vram it does not change when buffers are evicted.
            "amd-requested-vram" => {
                vram = value
                    .strip_suffix(" KiB")
                    .and_then(|v| v.parse::<u64>().ok())
            }
            _ => {}
        }
    }
    match (amdgpu, client, vram) {
        (true, Some(c), Some(v)) => Some((c, v * 1024)),
        _ => None,
    }
}

/// DRM VRAM by process. Duplicated fds share a client id and count once.
pub fn drm_vram(proc_root: &Path, tgid: u32) -> Option<u64> {
    let dir = fs::read_dir(proc_root.join(tgid.to_string()).join("fdinfo")).ok()?;
    let clients: BTreeMap<u64, u64> = dir
        .flatten()
        .filter_map(|e| fs::read_to_string(e.path()).ok())
        .filter_map(|t| parse_fdinfo(&t))
        .collect();
    (!clients.is_empty()).then(|| clients.values().sum())
}

/// KFD VRAM by process: the sum of its vram_<gpu_id> files.
pub fn kfd_vram(sys_root: &Path, tgid: u32) -> Option<u64> {
    let dir = fs::read_dir(sys_root.join("class/kfd/kfd/proc").join(tgid.to_string())).ok()?;
    let mut total = None;
    for e in dir.flatten() {
        if !e.file_name().to_string_lossy().starts_with("vram_") {
            continue;
        }
        if let Some(v) = fs::read_to_string(e.path())
            .ok()
            .and_then(|t| t.trim().parse::<u64>().ok())
        {
            *total.get_or_insert(0) += v;
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    // Layout from amdgpu_show_fdinfo() and drm_show_fdinfo() in v6.8 and v7.0.
    const FDINFO: &str = "pos:\t0\nflags:\t02100002\ndrm-driver:\tamdgpu\ndrm-client-id:\t12\n\
        drm-pdev:\t0000:03:00.0\npasid:\t32771\ndrm-memory-vram:\t900 KiB\n\
        amd-requested-vram:\t1024 KiB\n";

    #[test]
    fn reads_amdgpu_fdinfo_only() {
        assert_eq!(parse_fdinfo(FDINFO), Some((12, 1 << 20)));
        assert_eq!(parse_fdinfo(&FDINFO.replace("amdgpu", "i915")), None);
        assert_eq!(parse_fdinfo("pos:\t0\nflags:\t02\n"), None);
    }

    #[test]
    fn sums_proc_and_sysfs_once_per_client() {
        let root = std::env::temp_dir().join(format!("nooksctl-test-{}", std::process::id()));
        let fds = root.join("42/fdinfo");
        let kfd = root.join("class/kfd/kfd/proc/42");
        fs::create_dir_all(&fds).unwrap();
        fs::create_dir_all(&kfd).unwrap();
        fs::write(fds.join("3"), FDINFO).unwrap();
        fs::write(fds.join("4"), FDINFO).unwrap(); // dup() of fd 3
        fs::write(fds.join("5"), FDINFO.replace("\t12\n", "\t13\n")).unwrap();
        fs::write(kfd.join("vram_111"), "4096\n").unwrap();
        fs::write(kfd.join("vram_222"), "1\n").unwrap();
        fs::write(kfd.join("sdma_111"), "77\n").unwrap();
        let got = (
            drm_vram(&root, 42),
            kfd_vram(&root, 42),
            drm_vram(&root, 1),
            kfd_vram(&root, 1),
        );
        fs::remove_dir_all(&root).unwrap();
        assert_eq!(got, (Some(2 << 20), Some(4097), None, None));
    }
}
