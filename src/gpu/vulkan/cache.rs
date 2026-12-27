//! One bounded, private cache of opaque Vulkan driver data. Never load a
//! cache from a scene, project directory or installation directory.
use ash::vk;
use std::{
    env, fs,
    hash::{DefaultHasher, Hash, Hasher},
    io::{Read, Write},
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

const LIMIT: usize = 4 * 1024 * 1024;
const HEADER: usize = 32;
static UNIQUE: AtomicU64 = AtomicU64::new(0);

fn digest(value: impl Hash) -> u64 {
    let mut h = DefaultHasher::new();
    value.hash(&mut h);
    h.finish()
}

fn directory() -> Option<PathBuf> {
    let custom = env::var_os("RUST_CYCLES_CACHE_DIR");
    let base = if let Some(path) = custom {
        PathBuf::from(path)
    } else if cfg!(windows) {
        env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)?
            .join("RustCycles")
    } else {
        env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .or_else(|| env::var_os("HOME").map(|p| PathBuf::from(p).join(".cache")))?
            .join("rust-cycles")
    };
    base.is_absolute().then(|| base.join("vulkan-v1"))
}

pub(super) struct Cache {
    path: PathBuf,
    key: u64,
    header: [u8; HEADER],
}
impl Cache {
    pub fn new(device: &vk::PhysicalDeviceProperties, code: &[u32]) -> Option<Self> {
        let dir = directory()?;
        let mut header = [0; HEADER];
        for (i, n) in [32, 1, device.vendor_id, device.device_id]
            .iter()
            .enumerate()
        {
            header[i * 4..i * 4 + 4].copy_from_slice(&n.to_le_bytes());
        }
        header[16..].copy_from_slice(&device.pipeline_cache_uuid);
        let key = digest((header, device.driver_version, code));
        // A collision evicts an entry. It cannot change the selected shader.
        let path = dir.join(format!("{:02x}.bin", key % 128));
        Some(Self { path, key, header })
    }
    fn valid(&self, bytes: &[u8]) -> bool {
        bytes.len() > HEADER && bytes.len() <= LIMIT && bytes.starts_with(&self.header)
    }
    pub fn read(&self) -> Option<Vec<u8>> {
        let mut f = fs::File::open(&self.path).ok()?;
        let mut metadata = [0; 16];
        f.read_exact(&mut metadata).ok()?;
        if metadata[..8] != self.key.to_le_bytes() {
            return None;
        }
        let mut data = Vec::new();
        f.take(LIMIT as u64 + 1).read_to_end(&mut data).ok()?;
        (self.valid(&data) && metadata[8..] == digest(&data).to_le_bytes()).then_some(data)
    }
    pub fn save(&self, bytes: &[u8]) {
        if !self.valid(bytes) {
            return;
        }
        let dir = self.path.parent().unwrap();
        let mut builder = fs::DirBuilder::new();
        builder.recursive(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        if builder.create(dir).is_err() {
            return;
        }
        let tmp = self.path.with_extension(format!(
            "{}-{}.tmp",
            std::process::id(),
            UNIQUE.fetch_add(1, Ordering::Relaxed)
        ));
        let Ok(mut f) = fs::File::create_new(&tmp) else {
            return;
        };
        let result = f
            .write_all(&self.key.to_le_bytes())
            .and_then(|_| f.write_all(&digest(bytes).to_le_bytes()))
            .and_then(|_| f.write_all(bytes));
        drop(f);
        if result.and_then(|_| fs::rename(&tmp, &self.path)).is_err() {
            let _ = fs::remove_file(tmp);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_wrong_shader_and_incomplete_driver_payload() {
        let path =
            env::temp_dir().join(format!("rust-cycles-{}-cache-test.bin", std::process::id()));
        let mut cache = Cache {
            path,
            key: 13,
            header: [1; 32],
        };
        let data = [1; 96];
        cache.save(&data);
        assert_eq!(cache.read().unwrap(), data);
        cache.key += 1;
        assert!(cache.read().is_none());
        cache.key -= 1;
        cache.header[16] = 2;
        assert!(cache.read().is_none());
        cache.header[16] = 1;
        fs::OpenOptions::new()
            .write(true)
            .open(&cache.path)
            .unwrap()
            .set_len(64)
            .unwrap();
        assert!(cache.read().is_none());
        fs::remove_file(cache.path).unwrap();
    }
}
