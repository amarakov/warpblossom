use std::fs;
use std::path::{Path, PathBuf};

fn collect_files(root: &Path, out: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(root).expect("readable directory");
    let mut paths: Vec<PathBuf> = entries
        .map(|e| e.expect("valid dir entry").path())
        .collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            collect_files(&path, out);
        } else if path.is_file() {
            out.push(path);
        }
    }
}

fn find_rust_comment(src: &str) -> Option<(usize, &'static str)> {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut line = 1usize;

    while i < len {
        let b = bytes[i];
        if b == b'\n' {
            line += 1;
            i += 1;
            continue;
        }

        if b == b'r' || b == b'b' || b == b'c' {
            let mut j = i;
            if (b == b'b' || b == b'c') && j + 1 < len && bytes[j + 1] == b'r' {
                j += 1;
            }
            if bytes[j] == b'r' {
                let mut k = j + 1;
                let mut hashes = 0usize;
                while k < len && bytes[k] == b'#' {
                    hashes += 1;
                    k += 1;
                }
                if k < len && bytes[k] == b'"' {
                    i = k + 1;
                    while i < len {
                        if bytes[i] == b'\n' {
                            line += 1;
                            i += 1;
                            continue;
                        }
                        if bytes[i] == b'"' {
                            let mut close_hashes = 0usize;
                            let mut m = i + 1;
                            while close_hashes < hashes && m < len && bytes[m] == b'#' {
                                close_hashes += 1;
                                m += 1;
                            }
                            if close_hashes == hashes {
                                i = m;
                                break;
                            }
                        }
                        i += 1;
                    }
                    continue;
                }
            }
            if (b == b'b' || b == b'c') && i + 1 < len && bytes[i + 1] == b'"' {
                i += 2;
                while i < len {
                    if bytes[i] == b'\\' && i + 1 < len {
                        if bytes[i + 1] == b'\n' {
                            line += 1;
                        }
                        i += 2;
                        continue;
                    }
                    if bytes[i] == b'\n' {
                        line += 1;
                    }
                    if bytes[i] == b'"' {
                        i += 1;
                        break;
                    }
                    i += 1;
                }
                continue;
            }
            if b == b'b' && i + 1 < len && bytes[i + 1] == b'\'' {
                i += 2;
                if i < len && bytes[i] == b'\\' {
                    i += 2;
                } else {
                    i += 1;
                }
                while i < len && bytes[i] != b'\'' {
                    i += 1;
                }
                if i < len {
                    i += 1;
                }
                continue;
            }
        }

        if b == b'"' {
            i += 1;
            while i < len {
                if bytes[i] == b'\\' && i + 1 < len {
                    if bytes[i + 1] == b'\n' {
                        line += 1;
                    }
                    i += 2;
                    continue;
                }
                if bytes[i] == b'\n' {
                    line += 1;
                }
                if bytes[i] == b'"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }

        if b == b'\'' {
            if i + 2 < len && bytes[i + 1] == b'\\' {
                let mut k = i + 2;
                while k < len && k < i + 14 && bytes[k] != b'\'' && bytes[k] != b'\n' {
                    k += 1;
                }
                if k < len && bytes[k] == b'\'' {
                    i = k + 1;
                    continue;
                }
            } else if i + 2 < len && bytes[i + 2] == b'\'' && bytes[i + 1] != b'\n' {
                i += 3;
                continue;
            }
            i += 1;
            continue;
        }

        if b == b'/' && i + 1 < len {
            if bytes[i + 1] == b'/' {
                return Some((line, "line_comment"));
            }
            if bytes[i + 1] == b'*' {
                return Some((line, "block_comment"));
            }
        }

        i += 1;
    }
    None
}

fn find_hash_comment(src: &str) -> Option<usize> {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut in_double = false;
    let mut in_single = false;

    while i < len {
        let b = bytes[i];
        if b == b'\n' {
            line += 1;
            in_double = false;
            in_single = false;
            i += 1;
            continue;
        }
        if in_double {
            if b == b'\\' && i + 1 < len {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_double = false;
            }
            i += 1;
            continue;
        }
        if in_single {
            if b == b'\'' {
                in_single = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_double = true;
            i += 1;
            continue;
        }
        if b == b'\'' {
            in_single = true;
            i += 1;
            continue;
        }
        if b == b'#' {
            return Some(line);
        }
        i += 1;
    }
    None
}

#[test]
fn enforce_warpblossom_repo_contract() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    for dir in ["src", "tests", "examples", "benches", ".github"] {
        let p = manifest_dir.join(dir);
        if p.exists() {
            collect_files(&p, &mut files);
        }
    }
    for single in [
        "Cargo.toml",
        ".gitignore",
        "spec.json",
        "roadmap.json",
        "repo_contract.json",
    ] {
        let p = manifest_dir.join(single);
        if p.exists() {
            files.push(p);
        }
    }

    assert!(!manifest_dir.join("LICENSE").exists());
    assert!(!manifest_dir.join("README.md").exists());
    assert!(manifest_dir.join("LICENSE-MIT").exists());
    assert!(manifest_dir.join("LICENSE-APACHE").exists());

    for entry in fs::read_dir(&manifest_dir).expect("readable repo root") {
        let path = entry.expect("valid entry").path();
        if path.is_file() {
            let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
            assert_ne!(
                ext,
                "md",
                "markdown prose file forbidden: {}",
                path.display()
            );
        }
    }

    let forbidden_user_prefix = concat!("/", "Users/");
    let forbidden_tmp_prefix = concat!("/", "private/", "tmp");
    let forbidden_src_tokens = [
        concat!("std::sync::", "Arc"),
        concat!("parking_lot::", "RwLock"),
        concat!("std::sync::", "RwLock"),
        concat!("fusion_", "blossom"),
    ];

    for path in &files {
        let content = fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("failed to read {}: {}", path.display(), e));
        let rel = path.strip_prefix(&manifest_dir).unwrap_or(path);

        assert!(
            !content.contains(forbidden_user_prefix),
            "forbidden local user path found in {}",
            rel.display()
        );
        assert!(
            !content.contains(forbidden_tmp_prefix),
            "forbidden local tmp path found in {}",
            rel.display()
        );

        let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
        assert_ne!(ext, "md", "markdown prose file forbidden: {}", rel.display());

        if ext == "rs" {
            if let Some((line, kind)) = find_rust_comment(&content) {
                panic!(
                    "Rust {} found in {}:{} (zero-comment repo contract violated)",
                    kind,
                    rel.display(),
                    line
                );
            }
            if rel.starts_with("src") {
                for tok in forbidden_src_tokens {
                    assert!(
                        !content.contains(tok),
                        "forbidden runtime primitive '{}' found in {}",
                        tok,
                        rel.display()
                    );
                }
            }
        } else if ext == "toml" || ext == "yml" || ext == "yaml" || rel == Path::new(".gitignore") {
            if let Some(line) = find_hash_comment(&content) {
                panic!(
                    "Hash comment found in {}:{} (zero-comment repo contract violated)",
                    rel.display(),
                    line
                );
            }
        } else if ext == "json" {
            let parsed: Result<serde_json::Value, _> = serde_json::from_str(&content);
            assert!(
                parsed.is_ok(),
                "invalid JSON in {}: {:?}",
                rel.display(),
                parsed.err()
            );
        }
    }

    let cargo_toml = fs::read_to_string(manifest_dir.join("Cargo.toml")).expect("Cargo.toml");
    let mut in_runtime_deps = false;
    for line in cargo_toml.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') {
            in_runtime_deps = trimmed == "[dependencies]";
            continue;
        }
        if in_runtime_deps {
            assert!(
                !trimmed.contains(concat!("fusion-", "blossom")),
                "fusion-blossom forbidden in [dependencies]"
            );
        }
    }
}
