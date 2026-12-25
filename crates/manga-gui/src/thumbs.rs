use fast_image_resize::images::Image;
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use gpui::RenderImage;
use image::Frame;
use image::RgbaImage;
use manga_core::split::{load_page_rgb, PageRef};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, OnceLock};

pub const THUMB_W: u32 = 200;
pub const THUMB_H: u32 = 280;
pub const DEFAULT_CACHE_CAPACITY: usize = 256;
pub const DEFAULT_MAX_BYTES: usize = 64 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ThumbKey {
    pub path: PathBuf,
    pub region_tag: u8,
    fingerprint: Option<String>,
}

impl ThumbKey {
    pub fn from_page(page: &PageRef) -> Self {
        let region_tag = match page.region {
            manga_core::split::CropRegion::Full => 0,
            manga_core::split::CropRegion::RightHalf => 1,
            manga_core::split::CropRegion::LeftHalf => 2,
        };
        Self {
            path: page.path.clone(),
            region_tag,
            fingerprint: page.content_fingerprint.clone(),
        }
    }
}

struct ThumbEntry {
    image: Arc<RenderImage>,
    bytes: usize,
}

struct LruInner {
    max_entries: usize,
    max_bytes: usize,
    total_bytes: usize,
    order: VecDeque<ThumbKey>,
    map: HashMap<ThumbKey, ThumbEntry>,
    failed: HashSet<ThumbKey>,
    evicted: Vec<Arc<RenderImage>>,
    dirty: bool,
}

struct ThumbJob {
    cache: ThumbCache,
    key: ThumbKey,
    page: PageRef,
}

struct ThumbWorkQueue {
    /// LIFO priority queue: newest (currently visible) requests sit at the back.
    queue: VecDeque<ThumbJob>,
    queued: HashSet<ThumbKey>,
    in_flight: HashSet<ThumbKey>,
}

const MAX_QUEUED_THUMBS: usize = 24;
const THUMB_WORKER_THREADS: usize = 4;

fn thumb_work_queue() -> &'static Arc<(Mutex<ThumbWorkQueue>, Condvar)> {
    static WORKER: OnceLock<Arc<(Mutex<ThumbWorkQueue>, Condvar)>> = OnceLock::new();
    WORKER.get_or_init(|| {
        let shared = Arc::new((
            Mutex::new(ThumbWorkQueue {
                queue: VecDeque::with_capacity(MAX_QUEUED_THUMBS),
                queued: HashSet::with_capacity(MAX_QUEUED_THUMBS),
                in_flight: HashSet::with_capacity(THUMB_WORKER_THREADS * 2),
            }),
            Condvar::new(),
        ));
        for idx in 0..THUMB_WORKER_THREADS {
            let shared_w = Arc::clone(&shared);
            let _ = std::thread::Builder::new()
                .name(format!("thumb-worker-{idx}"))
                .spawn(move || {
                    let (lock, cvar) = &*shared_w;
                    loop {
                        let job = {
                            let mut guard = match lock.lock() {
                                Ok(g) => g,
                                Err(_) => break,
                            };
                            while guard.queue.is_empty() {
                                guard = match cvar.wait(guard) {
                                    Ok(g) => g,
                                    Err(_) => return,
                                };
                            }
                            let Some(job) = guard.queue.pop_back() else {
                                continue;
                            };
                            guard.queued.remove(&job.key);
                            guard.in_flight.insert(job.key.clone());
                            job
                        };

                        let decoded =
                            std::panic::catch_unwind(|| resize_page_to_thumb_rgba(&job.page))
                                .ok()
                                .flatten();
                        let failed = decoded.is_none();
                        if let Some(rgba) = decoded {
                            let n = rgba.as_raw().len();
                            job.cache.insert_with_bytes(
                                job.key.clone(),
                                rgba_to_render_image(rgba),
                                n,
                            );
                        }
                        if let Ok(mut l) = job.cache.inner.lock() {
                            if failed {
                                l.failed.insert(job.key.clone());
                            }
                            l.dirty = true;
                        }
                        if let Ok(mut guard) = lock.lock() {
                            guard.in_flight.remove(&job.key);
                        }
                    }
                });
        }
        shared
    })
}

impl LruInner {
    fn touch(&mut self, key: &ThumbKey) {
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
            self.order.push_back(key.clone());
        }
    }

    fn evict_over_limits(&mut self) {
        while (self.total_bytes > self.max_bytes || self.order.len() > self.max_entries)
            && !self.order.is_empty()
        {
            if let Some(oldest) = self.order.pop_front() {
                if let Some(removed) = self.map.remove(&oldest) {
                    self.total_bytes = self.total_bytes.saturating_sub(removed.bytes);
                    self.evicted.push(removed.image);
                }
            }
        }
    }
}

#[derive(Clone)]
pub struct ThumbCache {
    inner: Arc<Mutex<LruInner>>,
}

impl Default for ThumbCache {
    fn default() -> Self {
        Self::with_limits(DEFAULT_CACHE_CAPACITY, DEFAULT_MAX_BYTES)
    }
}

impl ThumbCache {
    pub fn new(capacity: usize) -> Self {
        Self::with_limits(capacity, DEFAULT_MAX_BYTES)
    }

    pub fn with_limits(max_entries: usize, max_bytes: usize) -> Self {
        let cap = max_entries.max(1);
        Self {
            inner: Arc::new(Mutex::new(LruInner {
                max_entries: cap,
                max_bytes,
                total_bytes: 0,
                order: VecDeque::with_capacity(cap.min(256)),
                failed: Default::default(),
                evicted: Vec::new(),
                dirty: false,
                map: HashMap::with_capacity(cap.min(256)),
            })),
        }
    }

    pub fn total_bytes(&self) -> usize {
        self.inner.lock().map(|g| g.total_bytes).unwrap_or(0)
    }

    pub fn entry_count(&self) -> usize {
        self.inner.lock().map(|g| g.map.len()).unwrap_or(0)
    }

    pub fn clear(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            let inner = &mut *guard;
            inner.order.clear();
            for (_, entry) in inner.map.drain() {
                inner.evicted.push(entry.image);
            }
            inner.failed.clear();
            inner.total_bytes = 0;
        }
    }

    pub fn take_evicted_images(&self) -> Vec<Arc<RenderImage>> {
        self.inner
            .lock()
            .map(|mut g| std::mem::take(&mut g.evicted))
            .unwrap_or_default()
    }

    pub fn get(&self, key: &ThumbKey) -> Option<Arc<RenderImage>> {
        let mut guard = self.inner.lock().ok()?;
        let img = guard.map.get(key)?.image.clone();
        guard.touch(key);
        Some(img)
    }

    pub fn take_dirty(&self) -> bool {
        self.inner
            .lock()
            .map(|mut l| std::mem::take(&mut l.dirty))
            .unwrap_or(false)
    }

    pub fn request(&self, page: &PageRef) -> Option<Arc<RenderImage>> {
        let key = ThumbKey::from_page(page);
        if let Some(image) = self.get(&key) {
            return Some(image);
        }
        if let Ok(l) = self.inner.lock() {
            if l.failed.contains(&key) {
                return None;
            }
        }
        let (lock, cvar) = &**thumb_work_queue();
        if let Ok(mut q) = lock.lock() {
            if q.in_flight.contains(&key) {
                return None;
            }
            if q.queued.contains(&key) {
                // Promote already-queued visible page to LIFO back so it decodes next.
                if let Some(pos) = q.queue.iter().position(|j| j.key == key) {
                    if let Some(job) = q.queue.remove(pos) {
                        q.queue.push_back(job);
                    }
                }
                return None;
            }
            while q.queue.len() >= MAX_QUEUED_THUMBS {
                if let Some(stale) = q.queue.pop_front() {
                    q.queued.remove(&stale.key);
                }
            }
            q.queued.insert(key.clone());
            q.queue.push_back(ThumbJob {
                cache: self.clone(),
                key,
                page: page.clone(),
            });
            cvar.notify_one();
        }
        None
    }

    pub fn insert(&self, key: ThumbKey, img: Arc<RenderImage>) {
        let estimated_bytes = (THUMB_W as usize)
            .saturating_mul(THUMB_H as usize)
            .saturating_mul(4);
        self.insert_with_bytes(key, img, estimated_bytes);
    }

    pub fn insert_with_bytes(&self, key: ThumbKey, img: Arc<RenderImage>, bytes: usize) {
        let Ok(mut guard) = self.inner.lock() else {
            return;
        };
        if let Some(prev) = guard.map.remove(&key) {
            guard.total_bytes = guard.total_bytes.saturating_sub(prev.bytes);
            guard.evicted.push(prev.image);
            if let Some(pos) = guard.order.iter().position(|k| k == &key) {
                guard.order.remove(pos);
            }
        }
        guard.order.push_back(key.clone());
        guard.total_bytes = guard.total_bytes.saturating_add(bytes);
        guard.map.insert(key, ThumbEntry { image: img, bytes });
        guard.evict_over_limits();
    }
}

pub fn resize_page_to_thumb_rgba(page: &PageRef) -> Option<RgbaImage> {
    let rgb = load_page_rgb(page).ok()?;
    let (w, h) = rgb.dimensions();
    if w == 0 || h == 0 {
        return None;
    }
    let scale = (THUMB_W as f32 / w as f32).min(THUMB_H as f32 / h as f32);
    let dst_w = ((w as f32 * scale).round() as u32).clamp(1, THUMB_W);
    let dst_h = ((h as f32 * scale).round() as u32).clamp(1, THUMB_H);

    let src = Image::from_vec_u8(w, h, rgb.as_raw().clone(), PixelType::U8x3).ok()?;
    let mut dst = Image::new(dst_w, dst_h, PixelType::U8x3);
    let mut resizer = Resizer::new();
    let opts = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Bilinear));
    resizer.resize(&src, &mut dst, &opts).ok()?;

    let buf = dst.into_vec();
    let mut rgba = Vec::with_capacity((dst_w * dst_h * 4) as usize);
    for px in buf.as_chunks::<3>().0 {
        rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
    }
    RgbaImage::from_raw(dst_w, dst_h, rgba)
}

pub fn rgba_to_render_image(mut rgba: RgbaImage) -> Arc<RenderImage> {
    for px in rgba.as_chunks_mut::<4>().0 {
        px.swap(0, 2);
    }
    let frame = Frame::new(rgba);
    Arc::new(RenderImage::new(vec![frame]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_key(name: &str) -> ThumbKey {
        ThumbKey {
            path: PathBuf::from(name),
            region_tag: 0,
            fingerprint: None,
        }
    }

    fn make_img(w: u32, h: u32) -> Arc<RenderImage> {
        rgba_to_render_image(RgbaImage::new(w, h))
    }

    #[test]
    fn test_t11_thumb_cache_byte_budget_lru_eviction() {
        // Each 10x10 RGBA thumbnail is 400 bytes. Budget fits 2 entries (800 bytes).
        let cache = ThumbCache::with_limits(16, 800);
        let k1 = make_key("p1.png");
        let k2 = make_key("p2.png");
        let k3 = make_key("p3.png");

        cache.insert_with_bytes(k1.clone(), make_img(10, 10), 400);
        cache.insert_with_bytes(k2.clone(), make_img(10, 10), 400);
        assert_eq!(cache.entry_count(), 2);
        assert_eq!(cache.total_bytes(), 800);

        // Access k1 so k2 becomes the least-recently-used entry.
        assert!(cache.get(&k1).is_some());

        // Inserting k3 (400 bytes) must evict k2 and keep k1 and k3.
        cache.insert_with_bytes(k3.clone(), make_img(10, 10), 400);
        assert_eq!(cache.entry_count(), 2);
        assert_eq!(cache.total_bytes(), 800);
        assert!(cache.get(&k1).is_some());
        assert!(cache.get(&k2).is_none());
        assert!(cache.get(&k3).is_some());
        assert_eq!(cache.take_evicted_images().len(), 1);
        assert!(cache.take_evicted_images().is_empty());

        cache.clear();
        assert_eq!(cache.entry_count(), 0);
        assert_eq!(cache.total_bytes(), 0);
        assert_eq!(cache.take_evicted_images().len(), 2);
    }
}
