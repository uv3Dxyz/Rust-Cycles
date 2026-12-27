//! A device owns one bounded film buffer. A batch hands disjoint chunks of
//! the host film to devices on demand, so a faster adapter can take more work.
use super::vulkan::Session;
use crate::Pixel;
use std::{sync::Mutex, thread};

pub(super) struct Worker {
    pub session: Session,
    pub fresh: bool,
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
        init: impl Fn(usize, usize) -> Result<Session, String>,
    ) -> Result<Self, String> {
        let size = if indices.len() == 1 {
            // Keep medium frames resident across preview batches. Bound
            // larger jobs to shorter dispatches and a smaller working set.
            if count <= 524288 { count } else { 262144 }
        } else {
            count.div_ceil(4 * indices.len()).min(32768)
        };
        let mut workers = vec![];
        for &index in indices {
            let session = init(index, size * words).map_err(|e| format!("GPU {index}: {e}"))?;
            workers.push(Worker {
                session,
                fresh: true,
            });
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
        let mut jobs = pixels.chunks_mut(size).enumerate();
        if self.workers.len() == 1 {
            for (i, p) in jobs {
                task(&mut self.workers[0], (i * size) as u32, p)?;
            }
            return Ok(());
        }
        // Reserve the first chunks so every selected adapter participates.
        let first: Vec<_> = jobs.by_ref().take(self.workers.len()).collect();
        let queue = Mutex::new(jobs);
        thread::scope(|scope| {
            let mut handles = vec![];
            for (worker, job) in self.workers.iter_mut().zip(first) {
                let (queue, task) = (&queue, &task);
                handles.push(scope.spawn(move || {
                    let mut job = Some(job);
                    while let Some((i, p)) = job {
                        task(worker, (i * size) as u32, p)?;
                        job = queue.lock().map_err(|_| "GPU tile queue poisoned")?.next();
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
