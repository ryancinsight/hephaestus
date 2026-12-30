//! Moirai-backed [`hephaestus_core::DispatchExecutor`] adapter.

use hephaestus_core::DispatchExecutor;

/// Zero-sized [`DispatchExecutor`] backed by `moirai_executor::global()`.
///
/// Single-task batches execute inline on the calling thread with zero
/// scheduler overhead; multi-task batches fan out through Moirai's scoped
/// work-stealing runtime.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct MoiraiDispatchExecutor;

impl DispatchExecutor for MoiraiDispatchExecutor {
    fn execute_all<'scope>(&self, mut tasks: Vec<Box<dyn FnOnce() + Send + 'scope>>) {
        match tasks.len() {
            0 => {}
            1 => {
                if let Some(task) = tasks.pop() {
                    task();
                }
            }
            _ => {
                let executor = moirai_executor::global();
                let result = executor.scope::<moirai_executor::SyncTask, _>(|scope| {
                    for task in tasks {
                        scope.spawn(move |_| task())?;
                    }
                    Ok(())
                });
                debug_assert!(
                    result.is_ok(),
                    "MoiraiDispatchExecutor scoped fan-out failed: {result:?}"
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn moirai_dispatch_executor_handles_empty_single_and_fanout() {
        let exec = MoiraiDispatchExecutor;
        exec.execute_all(Vec::new());

        let count = AtomicUsize::new(0);
        exec.execute_all(vec![Box::new(|| {
            count.fetch_add(1, Ordering::Relaxed);
        })]);
        assert_eq!(count.load(Ordering::Relaxed), 1);

        let total = AtomicUsize::new(0);
        let total_ref = &total;
        let tasks: Vec<Box<dyn FnOnce() + Send + '_>> = (0..4)
            .map(|i| {
                Box::new(move || {
                    total_ref.fetch_add(i + 1, Ordering::Relaxed);
                }) as Box<dyn FnOnce() + Send + '_>
            })
            .collect();
        exec.execute_all(tasks);
        assert_eq!(total.load(Ordering::Relaxed), 10);
    }
}
