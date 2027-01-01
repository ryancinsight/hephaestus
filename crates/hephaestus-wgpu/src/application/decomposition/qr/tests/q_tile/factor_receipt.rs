//! Preserve exact factor bytes outside timed sections for independently hashed
//! hosted qualification artifacts. No production dependency or custom hash.
use super::GpuQrDecomposition;
use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::process::Command;

pub(super) fn record(decomp: &GpuQrDecomposition) {
    let (m, n) = decomp.shape();
    let inner = decomp.inner();
    let arrays = [inner.packed(), inner.heads(), inner.betas()];
    assert_eq!(arrays[0].len(), m * n);
    assert_eq!(arrays[1].len(), m.min(n));
    assert_eq!(arrays[2].len(), m.min(n));

    // Hosted job supplies a fresh private directory per exact test and profile.
    let directory = PathBuf::from(
        std::env::var_os("HEPHAESTUS_Q_TILE_FACTOR_ARTIFACT_DIR")
            .expect("mandatory factor receipt artifact directory"),
    );
    assert!(directory.is_absolute() && directory.is_dir());
    let path = directory.join(format!("factor-{m}x{n}.bin"));
    let mut file = BufWriter::new(
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .expect("exclusive factor receipt"),
    );
    file.write_all(b"HEPHQF01")
        .expect("write factor receipt magic");
    for count in [m, n, arrays[0].len(), arrays[1].len(), arrays[2].len()] {
        file.write_all(
            &u64::try_from(count)
                .expect("factor dimension fits u64")
                .to_le_bytes(),
        )
        .expect("write factor receipt dimension");
    }
    for array in arrays {
        for &x in array {
            file.write_all(&x.to_bits().to_le_bytes())
                .expect("write exact factor bits");
        }
    }
    file.flush().expect("flush factor receipt");
    drop(file);

    // Standard Python SHA-256 is available on both hosted qualification
    // runners; the job independently verifies the uploaded artifact bytes.
    let digest = Command::new("python3")
        .args([
            "-I",
            "-c",
            "import hashlib,sys; print(hashlib.file_digest(open(sys.argv[1], 'rb'), 'sha256').hexdigest())",
        ])
        .arg(&path)
        .output()
        .expect("hash exact factor receipt");
    assert!(digest.status.success(), "factor receipt SHA-256 failed");
    let digest = std::str::from_utf8(&digest.stdout)
        .expect("SHA-256 output is UTF-8")
        .strip_suffix('\n')
        .expect("SHA-256 output terminator");
    assert_eq!(digest.len(), 64);
    assert!(
        digest
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
    );
    let byte_len = 48 + 4 * (m * n + 2 * m.min(n));
    assert_eq!(
        path.metadata().expect("read factor receipt metadata").len(),
        byte_len as u64
    );
    eprintln!("qr-tile shape={m}x{n} factor_sha256={digest} factor_bytes={byte_len}");
}
