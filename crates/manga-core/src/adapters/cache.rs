use crate::domain::{EngineError, ErrorCode, PageId, PipelineStage};
use crate::ports::{Embedding, FeatureExtractor, RunContext};
use crate::split::{compute_file_fingerprint, CropRegion, PageRef};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::UNIX_EPOCH;

const CACHE_MAGIC: [u8; 4] = *b"MFC1";
const CACHE_VERSION: u32 = 1;
const HEADER_LEN: usize = 4 + 4 + 8 + 4 + 8;
const CACHE_EXT: &str = "fvec";
const DEFAULT_MAX_BYTES: u64 = 256 * 1024 * 1024;

static CACHE_TEMP_NONCE: AtomicU64 = AtomicU64::new(0);

fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn fnv1a_hash(bytes: &[u8]) -> u64 {
    fnv1a_update(0xcbf29ce484222325, bytes)
}

fn region_tag(region: CropRegion) -> u8 {
    match region {
        CropRegion::Full => 0,
        CropRegion::RightHalf => 1,
        CropRegion::LeftHalf => 2,
    }
}

fn page_id_from_ref(page: &PageRef) -> PageId {
    PageId {
        source_root_id: page.source_root_id.clone(),
        relative_path: page.relative_path.clone(),
        region: page.region,
    }
}

/// Cache key uniquely identifying a page feature embedding.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FeatureCacheKey {
    pub content_fingerprint: String,
    pub region: CropRegion,
    pub model_id: String,
    pub model_version: String,
    pub preprocess_version: String,
}

impl FeatureCacheKey {
    pub fn digest_u64(&self) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        for part in [
            self.content_fingerprint.as_bytes(),
            &[region_tag(self.region)],
            self.model_id.as_bytes(),
            self.model_version.as_bytes(),
            self.preprocess_version.as_bytes(),
        ] {
            h = fnv1a_update(h, &(part.len() as u64).to_le_bytes());
            h = fnv1a_update(h, part);
        }
        h
    }

    pub fn file_name(&self) -> String {
        format!("{:016x}.{CACHE_EXT}", self.digest_u64())
    }
}

/// Configuration for the isolated on-disk feature cache.
#[derive(Debug, Clone)]
pub struct FeatureCacheConfig {
    pub cache_dir: PathBuf,
    pub max_bytes: u64,
}

impl Default for FeatureCacheConfig {
    fn default() -> Self {
        Self {
            cache_dir: std::env::temp_dir().join("manga_remake_feature_cache"),
            max_bytes: DEFAULT_MAX_BYTES,
        }
    }
}

impl FeatureCacheConfig {
    pub fn new(cache_dir: impl Into<PathBuf>, max_bytes: u64) -> Self {
        Self {
            cache_dir: cache_dir.into(),
            max_bytes,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CacheMetrics {
    pub hits: usize,
    pub misses: usize,
    pub corrupted: usize,
    pub extract_invocations: usize,
}

impl CacheMetrics {
    pub fn total(&self) -> usize {
        self.hits + self.misses
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum CacheLookup {
    Hit(Vec<f32>),
    Miss,
    Corrupted,
}

#[derive(Default)]
struct CacheInner {
    access_seq: u64,
    last_access: HashMap<String, u64>,
}

/// Pure-std checksummed binary disk store for page feature vectors with quota-based LRU eviction.
#[derive(Clone)]
pub struct FeatureCacheStore {
    config: FeatureCacheConfig,
    inner: Arc<Mutex<CacheInner>>,
}

impl FeatureCacheStore {
    pub fn new(config: FeatureCacheConfig) -> Self {
        Self {
            config,
            inner: Arc::new(Mutex::new(CacheInner::default())),
        }
    }

    pub fn config(&self) -> &FeatureCacheConfig {
        &self.config
    }

    fn entry_path(&self, key: &FeatureCacheKey) -> PathBuf {
        self.config.cache_dir.join(key.file_name())
    }

    fn is_cache_file(path: &Path) -> bool {
        path.is_file()
            && path
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case(CACHE_EXT))
                .unwrap_or(false)
    }

    fn encode_entry(key_digest: u64, vector: &[f32]) -> Result<Vec<u8>, EngineError> {
        if vector.is_empty() {
            return Err(EngineError::new(
                PipelineStage::Match,
                ErrorCode::InvalidShape,
                "无法缓存空特征向量",
            ));
        }
        if vector.iter().any(|v| !v.is_finite()) {
            return Err(EngineError::new(
                PipelineStage::Match,
                ErrorCode::InvalidShape,
                "无法缓存包含非有限值的特征向量",
            ));
        }
        let payload_len = vector.len().saturating_mul(4);
        let mut payload = Vec::with_capacity(payload_len);
        for &v in vector {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let checksum = fnv1a_hash(&payload);
        let mut buf = Vec::with_capacity(HEADER_LEN + payload_len);
        buf.extend_from_slice(&CACHE_MAGIC);
        buf.extend_from_slice(&CACHE_VERSION.to_le_bytes());
        buf.extend_from_slice(&key_digest.to_le_bytes());
        buf.extend_from_slice(&(vector.len() as u32).to_le_bytes());
        buf.extend_from_slice(&checksum.to_le_bytes());
        buf.extend_from_slice(&payload);
        Ok(buf)
    }

    fn decode_entry(bytes: &[u8], expected_key_digest: u64) -> Option<Vec<f32>> {
        if bytes.len() < HEADER_LEN {
            return None;
        }
        if bytes[0..4] != CACHE_MAGIC {
            return None;
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
        if version != CACHE_VERSION {
            return None;
        }
        let key_digest = u64::from_le_bytes(bytes[8..16].try_into().ok()?);
        if key_digest != expected_key_digest {
            return None;
        }
        let vec_len = u32::from_le_bytes(bytes[16..20].try_into().ok()?) as usize;
        if vec_len == 0 {
            return None;
        }
        let expected_checksum = u64::from_le_bytes(bytes[20..28].try_into().ok()?);
        let payload = &bytes[HEADER_LEN..];
        if payload.len() != vec_len.checked_mul(4)? {
            return None;
        }
        if fnv1a_hash(payload) != expected_checksum {
            return None;
        }
        let mut vec = Vec::with_capacity(vec_len);
        for chunk in payload.as_chunks::<4>().0 {
            let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if !v.is_finite() {
                return None;
            }
            vec.push(v);
        }
        Some(vec)
    }

    pub fn read(&self, key: &FeatureCacheKey) -> CacheLookup {
        let path = self.entry_path(key);
        let Ok(bytes) = fs::read(&path) else {
            return CacheLookup::Miss;
        };
        match Self::decode_entry(&bytes, key.digest_u64()) {
            Some(vec) => {
                if let Ok(mut guard) = self.inner.lock() {
                    guard.access_seq = guard.access_seq.wrapping_add(1);
                    let seq = guard.access_seq;
                    guard.last_access.insert(key.file_name(), seq);
                }
                CacheLookup::Hit(vec)
            }
            None => {
                let _ = fs::remove_file(&path);
                if let Ok(mut guard) = self.inner.lock() {
                    guard.last_access.remove(&key.file_name());
                }
                CacheLookup::Corrupted
            }
        }
    }

    pub fn write(&self, key: &FeatureCacheKey, vector: &[f32]) -> Result<(), EngineError> {
        fs::create_dir_all(&self.config.cache_dir).map_err(|e| {
            EngineError::new(
                PipelineStage::Match,
                ErrorCode::Io,
                format!("创建特征缓存目录失败: {e}"),
            )
        })?;
        let encoded = Self::encode_entry(key.digest_u64(), vector)?;
        let file_name = key.file_name();
        let target = self.config.cache_dir.join(&file_name);
        let nonce = CACHE_TEMP_NONCE.fetch_add(1, Ordering::Relaxed);
        let tmp = self
            .config
            .cache_dir
            .join(format!(".tmp_{}_{nonce}_{file_name}", std::process::id()));

        let backup = self
            .config
            .cache_dir
            .join(format!(".bak_{}_{nonce}_{file_name}", std::process::id()));

        let write_res = (|| -> std::io::Result<()> {
            let mut file = File::create(&tmp)?;
            file.write_all(&encoded)?;
            file.sync_all()?;
            drop(file);
            if target.exists() {
                fs::rename(&target, &backup)?;
                if let Err(e) = fs::rename(&tmp, &target) {
                    let _ = fs::rename(&backup, &target);
                    return Err(e);
                }
                let _ = fs::remove_file(&backup);
            } else {
                fs::rename(&tmp, &target)?;
            }
            Ok(())
        })();

        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp);
            return Err(EngineError::new(
                PipelineStage::Match,
                ErrorCode::Io,
                format!("写入特征缓存失败: {e}"),
            ));
        }

        if let Ok(mut guard) = self.inner.lock() {
            guard.access_seq = guard.access_seq.wrapping_add(1);
            let seq = guard.access_seq;
            guard.last_access.insert(file_name, seq);
        }
        self.evict_if_over_quota();
        Ok(())
    }

    fn evict_if_over_quota(&self) {
        let Ok(read_dir) = fs::read_dir(&self.config.cache_dir) else {
            return;
        };
        let access_snapshot: HashMap<String, u64> = self
            .inner
            .lock()
            .map(|g| g.last_access.clone())
            .unwrap_or_default();

        let mut entries: Vec<(PathBuf, String, u64, u128, u64)> = Vec::new();
        let mut total_bytes: u64 = 0;

        for entry in read_dir.flatten() {
            let path = entry.path();
            if !Self::is_cache_file(&path) {
                continue;
            }
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            let len = meta.len();
            total_bytes = total_bytes.saturating_add(len);
            let name = entry.file_name().to_string_lossy().to_string();
            let seq = access_snapshot.get(&name).copied().unwrap_or(0);
            let mtime_nanos = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            entries.push((path, name, seq, mtime_nanos, len));
        }

        if total_bytes <= self.config.max_bytes {
            return;
        }

        // Evict least-recently-used first: lower in-memory sequence, then older mtime, then name.
        entries.sort_by(|a, b| {
            a.2.cmp(&b.2)
                .then_with(|| a.3.cmp(&b.3))
                .then_with(|| a.1.cmp(&b.1))
        });

        let mut removed_names = Vec::new();
        for (path, name, _, _, len) in entries {
            if total_bytes <= self.config.max_bytes {
                break;
            }
            if fs::remove_file(&path).is_ok() {
                total_bytes = total_bytes.saturating_sub(len);
                removed_names.push(name);
            }
        }
        if !removed_names.is_empty() {
            if let Ok(mut guard) = self.inner.lock() {
                for name in removed_names {
                    guard.last_access.remove(&name);
                }
            }
        }
    }

    /// Deletes all `.fvec` entries inside `cache_dir` only (never touches outside directories).
    pub fn cleanup(&self) -> Result<usize, EngineError> {
        if !self.config.cache_dir.exists() {
            return Ok(0);
        }
        let read_dir = fs::read_dir(&self.config.cache_dir).map_err(|e| {
            EngineError::new(
                PipelineStage::Match,
                ErrorCode::Io,
                format!("读取特征缓存目录失败: {e}"),
            )
        })?;
        let mut removed = 0usize;
        for entry in read_dir.flatten() {
            let path = entry.path();
            if Self::is_cache_file(&path) && fs::remove_file(&path).is_ok() {
                removed += 1;
            }
        }
        if let Ok(mut guard) = self.inner.lock() {
            guard.last_access.clear();
        }
        Ok(removed)
    }

    pub fn total_bytes(&self) -> u64 {
        let Ok(read_dir) = fs::read_dir(&self.config.cache_dir) else {
            return 0;
        };
        read_dir
            .flatten()
            .filter_map(|e| {
                let p = e.path();
                if Self::is_cache_file(&p) {
                    e.metadata().ok().map(|m| m.len())
                } else {
                    None
                }
            })
            .sum()
    }

    pub fn entry_count(&self) -> usize {
        let Ok(read_dir) = fs::read_dir(&self.config.cache_dir) else {
            return 0;
        };
        read_dir
            .flatten()
            .filter(|e| Self::is_cache_file(&e.path()))
            .count()
    }
}

/// Decorator around any `FeatureExtractor` that caches embeddings on disk by
/// `(content_fingerprint, region, model_id, model_version, preprocess_version)`.
pub struct CachedFeatureExtractor {
    inner: Box<dyn FeatureExtractor>,
    store: FeatureCacheStore,
    model_version: String,
    preprocess_version: String,
    metrics: CacheMetrics,
}

impl CachedFeatureExtractor {
    pub fn new(
        inner: Box<dyn FeatureExtractor>,
        store: FeatureCacheStore,
        model_version: impl Into<String>,
        preprocess_version: impl Into<String>,
    ) -> Self {
        Self {
            inner,
            store,
            model_version: model_version.into(),
            preprocess_version: preprocess_version.into(),
            metrics: CacheMetrics::default(),
        }
    }

    pub fn metrics(&self) -> CacheMetrics {
        self.metrics
    }

    pub fn reset_metrics(&mut self) {
        self.metrics = CacheMetrics::default();
    }

    fn resolve_fingerprint(page: &PageRef) -> Option<String> {
        page.content_fingerprint
            .clone()
            .or_else(|| compute_file_fingerprint(&page.path).ok())
    }
}

impl FeatureExtractor for CachedFeatureExtractor {
    fn id(&self) -> &str {
        self.inner.id()
    }

    fn extract(
        &mut self,
        pages: &[PageRef],
        ctx: &RunContext,
    ) -> Result<Vec<Embedding>, EngineError> {
        if pages.is_empty() {
            return Ok(Vec::new());
        }
        ctx.check_cancelled(PipelineStage::Match)?;

        let model_id = self.inner.id().to_string();
        let mut results: Vec<Option<Embedding>> = vec![None; pages.len()];
        let mut missed_indices: Vec<usize> = Vec::new();
        let mut missed_keys: Vec<Option<FeatureCacheKey>> = Vec::new();

        for (idx, page) in pages.iter().enumerate() {
            let fp = Self::resolve_fingerprint(page);
            if let Some(content_fingerprint) = fp {
                let key = FeatureCacheKey {
                    content_fingerprint,
                    region: page.region,
                    model_id: model_id.clone(),
                    model_version: self.model_version.clone(),
                    preprocess_version: self.preprocess_version.clone(),
                };
                match self.store.read(&key) {
                    CacheLookup::Hit(vector) => {
                        self.metrics.hits += 1;
                        results[idx] = Some(Embedding {
                            page_id: page_id_from_ref(page),
                            vector,
                        });
                    }
                    CacheLookup::Corrupted => {
                        self.metrics.corrupted += 1;
                        self.metrics.misses += 1;
                        missed_indices.push(idx);
                        missed_keys.push(Some(key));
                    }
                    CacheLookup::Miss => {
                        self.metrics.misses += 1;
                        missed_indices.push(idx);
                        missed_keys.push(Some(key));
                    }
                }
            } else {
                self.metrics.misses += 1;
                missed_indices.push(idx);
                missed_keys.push(None);
            }
        }

        if !missed_indices.is_empty() {
            let missed_pages: Vec<PageRef> = missed_indices
                .iter()
                .map(|&idx| pages[idx].clone())
                .collect();
            self.metrics.extract_invocations += 1;
            let extracted = self.inner.extract(&missed_pages, ctx)?;
            if extracted.len() != missed_indices.len() {
                return Err(EngineError::new(
                    PipelineStage::Match,
                    ErrorCode::InvalidShape,
                    format!(
                        "特征提取数量不匹配：预期 {}，实际 {}",
                        missed_indices.len(),
                        extracted.len()
                    ),
                ));
            }
            for ((idx, key_opt), emb) in missed_indices
                .into_iter()
                .zip(missed_keys)
                .zip(extracted)
            {
                if let Some(key) = key_opt {
                    let _ = self.store.write(&key, &emb.vector);
                }
                results[idx] = Some(emb);
            }
        }

        results
            .into_iter()
            .enumerate()
            .map(|(i, opt)| {
                opt.ok_or_else(|| {
                    EngineError::new(
                        PipelineStage::Match,
                        ErrorCode::Other,
                        format!("内部错误：第 {i} 页特征结果缺失"),
                    )
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempDirGuard(PathBuf);

    impl TempDirGuard {
        fn new(label: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let dir = std::env::temp_dir().join(format!(
                "manga_t11_cache_{label}_{}_{nanos}",
                std::process::id()
            ));
            fs::create_dir_all(&dir).expect("create temp cache dir");
            Self(dir)
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    struct DeterministicExtractor {
        calls: Arc<AtomicUsize>,
        extracted_pages: Arc<AtomicUsize>,
    }

    impl FeatureExtractor for DeterministicExtractor {
        fn id(&self) -> &str {
            "matcher.resnet50"
        }

        fn extract(
            &mut self,
            pages: &[PageRef],
            _ctx: &RunContext,
        ) -> Result<Vec<Embedding>, EngineError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.extracted_pages
                .fetch_add(pages.len(), Ordering::Relaxed);
            Ok(pages
                .iter()
                .map(|p| {
                    let seed = fnv1a_hash(
                        p.content_fingerprint
                            .as_deref()
                            .unwrap_or("")
                            .as_bytes(),
                    );
                    let mut v = vec![0.0f32; 8];
                    for (i, slot) in v.iter_mut().enumerate() {
                        *slot = (((seed.wrapping_add(i as u64)) % 100) as f32 + 1.0) / 100.0;
                    }
                    Embedding {
                        page_id: page_id_from_ref(p),
                        vector: v,
                    }
                })
                .collect())
        }
    }

    fn make_page(idx: usize, fp: &str) -> PageRef {
        PageRef {
            path: PathBuf::from(format!("page_{idx:02}.png")),
            region: CropRegion::Full,
            display_name: format!("page_{idx:02}"),
            source_root_id: "raw".to_string(),
            relative_path: PathBuf::from(format!("page_{idx:02}.png")),
            content_fingerprint: Some(fp.to_string()),
        }
    }

    #[test]
    fn test_t11_cache_hit_and_single_page_invalidation() {
        let tmp = TempDirGuard::new("hit_invalidation");
        let store = FeatureCacheStore::new(FeatureCacheConfig::new(&tmp.0, 1024 * 1024));
        let calls = Arc::new(AtomicUsize::new(0));
        let extracted_pages = Arc::new(AtomicUsize::new(0));
        let mut cached = CachedFeatureExtractor::new(
            Box::new(DeterministicExtractor {
                calls: Arc::clone(&calls),
                extracted_pages: Arc::clone(&extracted_pages),
            }),
            store,
            "v1",
            "prep_v1",
        );

        let ctx = RunContext::new();
        let mut pages: Vec<PageRef> = (0..4)
            .map(|i| make_page(i, &format!("fp_{i}")))
            .collect();

        // First run: all 4 miss -> 1 extraction invocation for 4 pages.
        let out1 = cached.extract(&pages, &ctx).expect("first extract");
        assert_eq!(out1.len(), 4);
        assert_eq!(cached.metrics().hits, 0);
        assert_eq!(cached.metrics().misses, 4);
        assert_eq!(cached.metrics().extract_invocations, 1);

        // Second run with identical fingerprints: 0 extraction invocations, 4 hits.
        cached.reset_metrics();
        let out2 = cached.extract(&pages, &ctx).expect("second extract");
        assert_eq!(out2, out1);
        assert_eq!(cached.metrics().hits, 4);
        assert_eq!(cached.metrics().misses, 0);
        assert_eq!(cached.metrics().extract_invocations, 0);

        // Modify fingerprint of 1 single page -> only that 1 page is recomputed.
        pages[2].content_fingerprint = Some("fp_2_modified".to_string());
        cached.reset_metrics();
        let out3 = cached.extract(&pages, &ctx).expect("third extract");
        assert_eq!(out3.len(), 4);
        assert_eq!(cached.metrics().hits, 3);
        assert_eq!(cached.metrics().misses, 1);
        assert_eq!(cached.metrics().extract_invocations, 1);
        assert_eq!(out3[0], out1[0]);
        assert_eq!(out3[1], out1[1]);
        assert_ne!(out3[2], out1[2]);
        assert_eq!(out3[3], out1[3]);
    }

    #[test]
    fn test_t11_corrupted_cache_entry_recovers_cleanly() {
        let tmp = TempDirGuard::new("corrupt");
        let store = FeatureCacheStore::new(FeatureCacheConfig::new(&tmp.0, 1024 * 1024));
        let calls = Arc::new(AtomicUsize::new(0));
        let extracted_pages = Arc::new(AtomicUsize::new(0));
        let mut cached = CachedFeatureExtractor::new(
            Box::new(DeterministicExtractor {
                calls: Arc::clone(&calls),
                extracted_pages: Arc::clone(&extracted_pages),
            }),
            store.clone(),
            "v1",
            "prep_v1",
        );

        let ctx = RunContext::new();
        let pages = vec![make_page(0, "fp_corrupt_0"), make_page(1, "fp_corrupt_1")];
        let out1 = cached.extract(&pages, &ctx).expect("initial extract");

        // Corrupt bytes of page 0 cache file.
        let key0 = FeatureCacheKey {
            content_fingerprint: "fp_corrupt_0".to_string(),
            region: CropRegion::Full,
            model_id: "matcher.resnet50".to_string(),
            model_version: "v1".to_string(),
            preprocess_version: "prep_v1".to_string(),
        };
        let path0 = tmp.0.join(key0.file_name());
        let mut raw = fs::read(&path0).expect("read cached file");
        let last = raw.len() - 1;
        raw[last] ^= 0xFF;
        fs::write(&path0, &raw).expect("write corrupted file");

        cached.reset_metrics();
        let out2 = cached.extract(&pages, &ctx).expect("recover extract");
        assert_eq!(out2, out1);
        assert_eq!(cached.metrics().corrupted, 1);
        assert_eq!(cached.metrics().misses, 1);
        assert_eq!(cached.metrics().hits, 1);
        assert_eq!(cached.metrics().extract_invocations, 1);
    }

    #[test]
    fn test_t11_quota_eviction_and_isolation() {
        let tmp = TempDirGuard::new("quota");
        let external_dir = TempDirGuard::new("external");
        let external_file = external_dir.0.join("user_output.png");
        fs::write(&external_file, b"keep-me").expect("write external file");

        // Each 8-float entry is 28 + 32 = 60 bytes. Allow at most 2 entries (120 bytes).
        let store = FeatureCacheStore::new(FeatureCacheConfig::new(&tmp.0, 120));
        let vec = vec![0.1f32; 8];
        for i in 0..5 {
            let key = FeatureCacheKey {
                content_fingerprint: format!("evict_{i}"),
                region: CropRegion::Full,
                model_id: "matcher.resnet50".to_string(),
                model_version: "v1".to_string(),
                preprocess_version: "prep_v1".to_string(),
            };
            store.write(&key, &vec).expect("write cache entry");
        }

        assert!(store.total_bytes() <= 120);
        assert_eq!(store.entry_count(), 2);
        // External directory untouched.
        assert_eq!(
            fs::read(&external_file).expect("read external"),
            b"keep-me"
        );

        let removed = store.cleanup().expect("cleanup");
        assert_eq!(removed, 2);
        assert_eq!(store.entry_count(), 0);
        assert!(external_file.exists());
    }
}
