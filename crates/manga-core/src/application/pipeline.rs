use crate::domain::{EngineError, PageId, PipelineStage};
use crate::ports::RunContext;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::sync_channel;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// Resource limits for the bounded 3-stage concurrent batch pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PipelineBudget {
    pub decode_queue_cap: usize,
    pub save_queue_cap: usize,
    pub max_in_flight_pixels: u64,
}

impl Default for PipelineBudget {
    fn default() -> Self {
        Self {
            decode_queue_cap: 4,
            save_queue_cap: 4,
            max_in_flight_pixels: 64 * 1024 * 1024,
        }
    }
}

/// Work descriptor entering the batch pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelinePageItem {
    pub index: usize,
    pub page_id: PageId,
    pub pixel_count: u64,
}

/// Per-page result produced by both serial and bounded concurrent pipelines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelinePageResult<T> {
    pub index: usize,
    pub page_id: PageId,
    pub output: T,
    pub elapsed_ms: u128,
}

/// Execution telemetry recorded for a pipeline run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PipelineStats {
    pub peak_in_flight_pixels: u64,
    pub total_elapsed_ms: u128,
    pub page_count: usize,
}

struct BudgetState {
    in_flight: u64,
    peak: u64,
    aborted: bool,
}

struct PixelBudget {
    max_pixels: u64,
    state: Mutex<BudgetState>,
    cvar: Condvar,
}

impl PixelBudget {
    fn new(max_pixels: u64) -> Self {
        Self {
            max_pixels,
            state: Mutex::new(BudgetState {
                in_flight: 0,
                peak: 0,
                aborted: false,
            }),
            cvar: Condvar::new(),
        }
    }

    /// Blocks until adding `requested` fits inside `max_pixels`, except that when
    /// `in_flight == 0` a single oversized page is allowed to proceed exclusively.
    /// Returns `false` immediately when aborted or cancelled.
    fn acquire(&self, requested: u64, cancel: Option<&AtomicBool>) -> bool {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if guard.aborted || cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return false;
            }
            if guard.in_flight == 0
                || guard.in_flight.saturating_add(requested) <= self.max_pixels
            {
                break;
            }
            guard = match cancel {
                Some(_) => {
                    self.cvar
                        .wait_timeout(guard, Duration::from_millis(10))
                        .unwrap_or_else(|e| e.into_inner())
                        .0
                }
                None => self.cvar.wait(guard).unwrap_or_else(|e| e.into_inner()),
            };
        }
        guard.in_flight = guard.in_flight.saturating_add(requested);
        if guard.in_flight > guard.peak {
            guard.peak = guard.in_flight;
        }
        true
    }

    fn abort(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.aborted = true;
        self.cvar.notify_all();
    }

    fn release(&self, requested: u64) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.in_flight = guard.in_flight.saturating_sub(requested);
        self.cvar.notify_all();
    }

    fn peak(&self) -> u64 {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).peak
    }

    #[cfg(test)]
    fn in_flight(&self) -> u64 {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).in_flight
    }
}

/// Deterministic serial reference runner (Decode -> Infer -> Save per page).
pub fn run_serial_pipeline<D, P, T, FDecode, FInfer, FSave>(
    items: &[PipelinePageItem],
    ctx: &RunContext,
    mut decode: FDecode,
    mut infer: FInfer,
    mut save: FSave,
) -> Result<(Vec<PipelinePageResult<T>>, PipelineStats), EngineError>
where
    FDecode: FnMut(&PipelinePageItem) -> Result<D, EngineError>,
    FInfer: FnMut(&PipelinePageItem, D) -> Result<P, EngineError>,
    FSave: FnMut(&PipelinePageItem, P) -> Result<T, EngineError>,
{
    let total_start = Instant::now();
    let mut results = Vec::with_capacity(items.len());
    let mut peak = 0u64;

    for item in items {
        ctx.check_cancelled(PipelineStage::Export)?;
        let page_start = Instant::now();
        if item.pixel_count > peak {
            peak = item.pixel_count;
        }
        let decoded = decode(item)?;
        let processed = infer(item, decoded)?;
        let output = save(item, processed)?;
        results.push(PipelinePageResult {
            index: item.index,
            page_id: item.page_id.clone(),
            output,
            elapsed_ms: page_start.elapsed().as_millis(),
        });
    }

    results.sort_by_key(|a| a.index);
    let stats = PipelineStats {
        peak_in_flight_pixels: peak,
        total_elapsed_ms: total_start.elapsed().as_millis(),
        page_count: results.len(),
    };
    Ok((results, stats))
}

/// Bounded 3-stage concurrent batch pipeline:
/// Decode Queue -> Single Inference Worker -> Save Queue.
/// Uses `sync_channel` and a pixel-budget semaphore (`Mutex<u64> + Condvar`) for backpressure,
/// merging outputs deterministically sorted by original `index`.
pub fn run_bounded_pipeline<D, P, T, FDecode, FInfer, FSave>(
    items: &[PipelinePageItem],
    budget: PipelineBudget,
    ctx: &RunContext,
    decode: FDecode,
    infer: FInfer,
    save: FSave,
) -> Result<(Vec<PipelinePageResult<T>>, PipelineStats), EngineError>
where
    D: Send,
    P: Send,
    T: Send,
    FDecode: Fn(&PipelinePageItem) -> Result<D, EngineError> + Send,
    FInfer: FnMut(&PipelinePageItem, D) -> Result<P, EngineError> + Send,
    FSave: FnMut(&PipelinePageItem, P) -> Result<T, EngineError> + Send,
{
    let pixel_budget = Arc::new(PixelBudget::new(budget.max_in_flight_pixels));
    run_bounded_pipeline_with_budget(items, budget, &pixel_budget, ctx, decode, infer, save)
}

fn run_bounded_pipeline_with_budget<D, P, T, FDecode, FInfer, FSave>(
    items: &[PipelinePageItem],
    budget: PipelineBudget,
    pixel_budget: &Arc<PixelBudget>,
    ctx: &RunContext,
    decode: FDecode,
    infer: FInfer,
    save: FSave,
) -> Result<(Vec<PipelinePageResult<T>>, PipelineStats), EngineError>
where
    D: Send,
    P: Send,
    T: Send,
    FDecode: Fn(&PipelinePageItem) -> Result<D, EngineError> + Send,
    FInfer: FnMut(&PipelinePageItem, D) -> Result<P, EngineError> + Send,
    FSave: FnMut(&PipelinePageItem, P) -> Result<T, EngineError> + Send,
{
    let total_start = Instant::now();
    if items.is_empty() {
        return Ok((Vec::new(), PipelineStats::default()));
    }

    let (decode_tx, decode_rx) =
        sync_channel::<(PipelinePageItem, D, Instant)>(budget.decode_queue_cap.max(1));
    let (save_tx, save_rx) =
        sync_channel::<(PipelinePageItem, P, Instant)>(budget.save_queue_cap.max(1));

    let first_err: Arc<Mutex<Option<EngineError>>> = Arc::new(Mutex::new(None));
    let record_err = |err: EngineError, slot: &Arc<Mutex<Option<EngineError>>>| {
        if let Ok(mut g) = slot.lock() {
            if g.is_none() {
                *g = Some(err);
            }
        }
    };

    let mut results: Vec<PipelinePageResult<T>> = Vec::with_capacity(items.len());

    std::thread::scope(|scope| {
        let decode_budget = Arc::clone(pixel_budget);
        let decode_err = Arc::clone(&first_err);
        let decode_ctx = ctx.clone();

        // Stage 1: Bounded decode stage with pixel budget backpressure.
        scope.spawn(move || {
            for item in items {
                if let Err(e) = decode_ctx.check_cancelled(PipelineStage::Scan) {
                    record_err(e, &decode_err);
                    decode_budget.abort();
                    break;
                }
                if decode_err.lock().map(|g| g.is_some()).unwrap_or(false) {
                    decode_budget.abort();
                    break;
                }
                if !decode_budget.acquire(item.pixel_count, Some(decode_ctx.cancel_flag())) {
                    if let Err(e) = decode_ctx.check_cancelled(PipelineStage::Scan) {
                        record_err(e, &decode_err);
                    }
                    decode_budget.abort();
                    break;
                }
                let page_start = Instant::now();
                match decode(item) {
                    Ok(decoded) => {
                        if decode_tx.send((item.clone(), decoded, page_start)).is_err() {
                            decode_budget.release(item.pixel_count);
                            decode_budget.abort();
                            break;
                        }
                    }
                    Err(e) => {
                        decode_budget.release(item.pixel_count);
                        record_err(e, &decode_err);
                        decode_budget.abort();
                        break;
                    }
                }
            }
            drop(decode_tx);
        });

        let infer_budget = Arc::clone(pixel_budget);
        let infer_err = Arc::clone(&first_err);
        let infer_ctx = ctx.clone();
        let mut infer_fn = infer;

        // Stage 2: Single inference worker.
        scope.spawn(move || {
            while let Ok((item, decoded, page_start)) = decode_rx.recv() {
                if let Err(e) = infer_ctx.check_cancelled(PipelineStage::Segment) {
                    infer_budget.release(item.pixel_count);
                    record_err(e, &infer_err);
                    infer_budget.abort();
                    break;
                }
                if infer_err.lock().map(|g| g.is_some()).unwrap_or(false) {
                    infer_budget.release(item.pixel_count);
                    infer_budget.abort();
                    break;
                }
                match infer_fn(&item, decoded) {
                    Ok(processed) => {
                        if save_tx.send((item.clone(), processed, page_start)).is_err() {
                            infer_budget.release(item.pixel_count);
                            infer_budget.abort();
                            break;
                        }
                    }
                    Err(e) => {
                        infer_budget.release(item.pixel_count);
                        record_err(e, &infer_err);
                        infer_budget.abort();
                        break;
                    }
                }
            }
            drop(save_tx);
            while let Ok((item, _, _)) = decode_rx.recv() {
                infer_budget.release(item.pixel_count);
            }
        });

        // Stage 3: Save stage (runs on caller thread inside scope, releases pixel budget).
        {
            let mut save_fn = save;
            let mut stage3_aborted = false;
            while let Ok((item, processed, page_start)) = save_rx.recv() {
                if let Err(e) = ctx.check_cancelled(PipelineStage::Export) {
                    pixel_budget.release(item.pixel_count);
                    record_err(e, &first_err);
                    pixel_budget.abort();
                    stage3_aborted = true;
                    break;
                }
                let save_res = save_fn(&item, processed);
                pixel_budget.release(item.pixel_count);
                match save_res {
                    Ok(output) => {
                        results.push(PipelinePageResult {
                            index: item.index,
                            page_id: item.page_id,
                            output,
                            elapsed_ms: page_start.elapsed().as_millis(),
                        });
                    }
                    Err(e) => {
                        record_err(e, &first_err);
                        pixel_budget.abort();
                        stage3_aborted = true;
                        break;
                    }
                }
            }
            if stage3_aborted {
                while let Ok((item, _, _)) = save_rx.recv() {
                    pixel_budget.release(item.pixel_count);
                }
            }
            drop(save_rx);
        }
    });

    if let Some(err) = first_err.lock().ok().and_then(|mut g| g.take()) {
        return Err(err);
    }

    results.sort_by_key(|a| a.index);
    let stats = PipelineStats {
        peak_in_flight_pixels: pixel_budget.peak(),
        total_elapsed_ms: total_start.elapsed().as_millis(),
        page_count: results.len(),
    };
    Ok((results, stats))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::split::CropRegion;
    use std::path::PathBuf;

    fn make_item(index: usize, pixel_count: u64) -> PipelinePageItem {
        PipelinePageItem {
            index,
            page_id: PageId {
                source_root_id: "raw".to_string(),
                relative_path: PathBuf::from(format!("p_{index:02}.png")),
                region: CropRegion::Full,
            },
            pixel_count,
        }
    }

    #[test]
    fn test_t11_bounded_pipeline_matches_serial_and_respects_pixel_budget() {
        let items: Vec<PipelinePageItem> = (0..16)
            .map(|i| {
                // Mix of normal pages and one oversized page (1200 > budget 1000).
                let px = if i == 5 {
                    1200
                } else {
                    200 + ((i % 4) as u64) * 100
                };
                make_item(i, px)
            })
            .collect();

        let ctx = RunContext::new();
        let (serial_res, _serial_stats) = run_serial_pipeline(
            &items,
            &ctx,
            |item| Ok(vec![(item.index as u8).wrapping_mul(7); 16]),
            |item, mut buf| {
                for b in &mut buf {
                    *b = b.wrapping_add((item.pixel_count % 251) as u8);
                }
                Ok(buf)
            },
            |_item, buf| Ok(buf),
        )
        .expect("serial pipeline");

        let budget = PipelineBudget {
            decode_queue_cap: 3,
            save_queue_cap: 3,
            max_in_flight_pixels: 1000,
        };
        let (bounded_res, bounded_stats) = run_bounded_pipeline(
            &items,
            budget,
            &ctx,
            |item| Ok(vec![(item.index as u8).wrapping_mul(7); 16]),
            |item, mut buf| {
                for b in &mut buf {
                    *b = b.wrapping_add((item.pixel_count % 251) as u8);
                }
                Ok(buf)
            },
            |_item, buf| Ok(buf),
        )
        .expect("bounded pipeline");

        assert_eq!(serial_res.len(), 16);
        assert_eq!(bounded_res.len(), 16);
        for (s, b) in serial_res.iter().zip(bounded_res.iter()) {
            assert_eq!(s.index, b.index);
            assert_eq!(s.page_id, b.page_id);
            assert_eq!(s.output, b.output);
        }
        // Peak in-flight never exceeds max(budget, single largest oversized page).
        assert!(bounded_stats.peak_in_flight_pixels <= 1200);
        assert!(bounded_stats.peak_in_flight_pixels >= 1200);
    }

    #[test]
    fn test_t11_bounded_pipeline_strictly_caps_normal_pages() {
        let items: Vec<PipelinePageItem> = (0..16).map(|i| make_item(i, 300)).collect();
        let ctx = RunContext::new();
        let budget = PipelineBudget {
            decode_queue_cap: 4,
            save_queue_cap: 4,
            max_in_flight_pixels: 650,
        };
        let (res, stats) = run_bounded_pipeline(
            &items,
            budget,
            &ctx,
            |item| Ok(item.index),
            |_item, v| Ok(v * 2),
            |_item, v| Ok(v + 1),
        )
        .expect("bounded normal");
        assert_eq!(res.len(), 16);
        assert!(stats.peak_in_flight_pixels <= 650);
    }

    #[test]
    fn test_bounded_pipeline_stage3_error_does_not_deadlock_or_leak_budget() {
        use crate::domain::ErrorCode;
        use std::sync::mpsc;

        let items: Vec<PipelinePageItem> = (0..12).map(|i| make_item(i, 100)).collect();
        let budget = PipelineBudget {
            decode_queue_cap: 2,
            save_queue_cap: 2,
            max_in_flight_pixels: 800,
        };
        let pixel_budget = Arc::new(PixelBudget::new(budget.max_in_flight_pixels));
        let pb_clone = Arc::clone(&pixel_budget);
        let (done_tx, done_rx) = mpsc::channel();

        std::thread::spawn(move || {
            let ctx = RunContext::new();
            let res = run_bounded_pipeline_with_budget(
                &items,
                budget,
                &pb_clone,
                &ctx,
                |item| Ok(item.index),
                |_item, v| Ok(v),
                |item, _v| {
                    if item.index == 0 {
                        std::thread::sleep(Duration::from_millis(30));
                        Err(EngineError::new(
                            PipelineStage::Export,
                            ErrorCode::Io,
                            "disk full",
                        ))
                    } else {
                        Ok(item.index)
                    }
                },
            );
            let _ = done_tx.send(res);
        });

        let res = done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("stage 3 error must not deadlock");
        assert!(matches!(res, Err(e) if e.code == ErrorCode::Io));
        assert_eq!(pixel_budget.in_flight(), 0);
    }

    #[test]
    fn test_bounded_pipeline_stage2_error_and_cancel_under_tight_budget() {
        use crate::domain::ErrorCode;
        use std::sync::mpsc;

        let items: Vec<PipelinePageItem> = (0..10).map(|i| make_item(i, 500)).collect();
        let budget = PipelineBudget {
            decode_queue_cap: 2,
            save_queue_cap: 2,
            max_in_flight_pixels: 600,
        };

        // (1) Stage 2 error under tight budget.
        let pb_err = Arc::new(PixelBudget::new(budget.max_in_flight_pixels));
        let pb_err_clone = Arc::clone(&pb_err);
        let items_err = items.clone();
        let (tx1, rx1) = mpsc::channel();
        std::thread::spawn(move || {
            let ctx = RunContext::new();
            let res = run_bounded_pipeline_with_budget(
                &items_err,
                budget,
                &pb_err_clone,
                &ctx,
                |item| Ok(item.index),
                |item, v| {
                    std::thread::sleep(Duration::from_millis(5));
                    if item.index == 2 {
                        Err(EngineError::new(
                            PipelineStage::Segment,
                            ErrorCode::Other,
                            "infer failed",
                        ))
                    } else {
                        Ok(v)
                    }
                },
                |_item, v| Ok(v),
            );
            let _ = tx1.send(res);
        });
        let res1 = rx1
            .recv_timeout(Duration::from_secs(5))
            .expect("stage 2 error must not deadlock");
        assert!(matches!(res1, Err(e) if e.code == ErrorCode::Other));
        assert_eq!(pb_err.in_flight(), 0);

        // (2) Cancellation under tight budget.
        let pb_cancel = Arc::new(PixelBudget::new(budget.max_in_flight_pixels));
        let pb_cancel_clone = Arc::clone(&pb_cancel);
        let (tx2, rx2) = mpsc::channel();
        std::thread::spawn(move || {
            let ctx = RunContext::new();
            let ctx_infer = ctx.clone();
            let res = run_bounded_pipeline_with_budget(
                &items,
                budget,
                &pb_cancel_clone,
                &ctx,
                |item| Ok(item.index),
                move |item, v| {
                    std::thread::sleep(Duration::from_millis(5));
                    if item.index == 1 {
                        ctx_infer.cancel();
                    }
                    Ok(v)
                },
                |_item, v| Ok(v),
            );
            let _ = tx2.send(res);
        });
        let res2 = rx2
            .recv_timeout(Duration::from_secs(5))
            .expect("cancellation must not deadlock");
        assert!(matches!(res2, Err(e) if e.code == ErrorCode::Cancelled));
        assert_eq!(pb_cancel.in_flight(), 0);
    }
}
