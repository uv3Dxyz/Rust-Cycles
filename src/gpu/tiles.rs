//! A device owns one bounded film buffer. A batch hands disjoint chunks of
//! the host film to devices on demand, so a faster adapter can take more work.
use super::vulkan::Session;
use crate::Pixel;
use std::{sync::Mutex, thread};

pub(super) struct Worker {
    pub session: Session,
    tile: usize,
}
struct Queue<'a> {
    pixels: &'a mut [Pixel],
    offset: u32,
}
impl<'a> Queue<'a> {
    fn take(&mut self, size: usize) -> Option<(u32, &'a mut [Pixel])> {
        let n = self.pixels.len().min(size);
        if n == 0 {
            return None;
        }
        let (chunk, tail) = std::mem::take(&mut self.pixels).split_at_mut(n);
        self.pixels = tail;
        let start = self.offset;
        self.offset += n as u32;
        Some((start, chunk))
    }
}
pub(super) struct Pool {
    workers: Vec<Worker>,
    size: usize,
}
impl Pool {
    pub fn new(
        count: usize,
        words: usize,
        indices: &[usize],
        init: impl Fn(usize, usize) -> Result<Session, String> + Sync,
    ) -> Result<Self, String> {
        let size = if indices.len() == 1 {
            // Keep medium frames resident across preview batches. Bound
            // larger jobs to shorter dispatches and a smaller working set.
            if count <= 524288 { count } else { 262144 }
        } else {
            count.div_ceil(4 * indices.len()).min(32768)
        };
        let prepare = |index| {
            let session = init(index, size * words).map_err(|e| format!("GPU {index}: {e}"))?;
            Ok::<_, String>(Worker {
                session,
                tile: size,
            })
        };
        // Device creation, acceleration builds and driver compilation are
        // independent. Limit concurrent staging memory to two packed scenes.
        // Preserve adapter order and join the helper even on a setup error.
        let mut workers = Vec::with_capacity(indices.len());
        for pair in indices.chunks(2) {
            if let &[first, second] = pair {
                thread::scope(|scope| {
                    let helper = thread::Builder::new().spawn_scoped(scope, || prepare(second));
                    let a = prepare(first);
                    let b = match helper {
                        Ok(handle) => handle.join().map_err(|_| "GPU setup worker panicked")?,
                        Err(_) => prepare(second),
                    };
                    workers.push(a?);
                    workers.push(b?);
                    Ok::<_, String>(())
                })?;
            } else {
                workers.push(prepare(pair[0])?);
            }
        }
        // A single large tile on an integrated adapter can outlast the
        // entire discrete workload. Give it small workgroup-aligned chunks
        // and let it request more immediately when it finishes.
        if workers.iter().any(|w| w.session.discrete) {
            for w in &mut workers {
                if !w.session.discrete {
                    w.tile = size.div_ceil(16).next_multiple_of(64).min(size);
                }
            }
        }
        Ok(Self { workers, size })
    }
    pub fn resident(&self, count: usize) -> bool {
        self.workers.len() == 1 && count == self.size
    }
    pub fn tiles(
        &mut self,
        pixels: &mut [Pixel],
        task: impl Fn(&mut Worker, u32, &mut [Pixel]) -> Result<(), String> + Sync,
    ) -> Result<(), String> {
        let size = self.size;
        if self.workers.len() == 1 {
            for (i, p) in pixels.chunks_mut(size).enumerate() {
                task(&mut self.workers[0], (i * size) as u32, p)?;
            }
            return Ok(());
        }
        // Reserve the first chunks so every selected adapter participates.
        let mut jobs = Queue { pixels, offset: 0 };
        let first: Vec<_> = self
            .workers
            .iter()
            .map_while(|w| jobs.take(w.tile))
            .collect();
        let queue = Mutex::new(jobs);
        thread::scope(|scope| {
            let mut handles = vec![];
            for (worker, job) in self.workers.iter_mut().zip(first) {
                let (queue, task) = (&queue, &task);
                handles.push(scope.spawn(move || {
                    let mut job = Some(job);
                    while let Some((start, p)) = job {
                        task(worker, start, p)?;
                        job = queue
                            .lock()
                            .map_err(|_| "GPU tile queue poisoned")?
                            .take(worker.tile);
                    }
                    Ok::<_, String>(())
                }));
            }
            for handle in handles {
                handle.join().map_err(|_| "GPU worker panicked")??;
            }
            Ok(())
        })
    }
}

#[test]
fn variable_tiles_preserve_global_pixel_indices() {
    let mut pixels = vec![Pixel::default(); 1051];
    let mut jobs = Queue {
        pixels: &mut pixels,
        offset: 0,
    };
    for size in [256, 64, 256, 64, 64, 256, 256] {
        let (start, tile) = jobs.take(size).unwrap();
        assert!(tile.len() <= size);
        for (i, p) in tile.iter_mut().enumerate() {
            p.samples = start + i as u32 + 1;
        }
    }
    assert!(jobs.take(1).is_none());
    assert!(
        pixels
            .iter()
            .enumerate()
            .all(|(i, p)| p.samples == i as u32 + 1)
    );
}
