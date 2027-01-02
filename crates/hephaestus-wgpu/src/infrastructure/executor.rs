//! Moirai-backed [`hephaestus_core::DispatchExecutor`] adapter.

use hephaestus_core::DispatchExecutor;

/// Zero-sized [`DispatchExecutor`] backed by `moirai_executor::global()`.
///
/// Single-task batches execute inline on the calling thread with zero
/// scheduler overhead; multi-task batches fan out through Moirai's scoped
/// work-stealing runtime.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct MoiraiDispatchExecutor;

impl MoiraiDispatchExecutor {
    fn execute_scope_on<'scope>(
        executor: &moirai_executor::HybridExecutor,
        mut tasks: Vec<Box<dyn FnOnce() + Send + 'scope>>,
    ) -> hephaestus_core::Result<()> {
        match tasks.len() {
            0 => Ok(()),
            1 => {
                if let Some(task) = tasks.pop() {
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(task)).map_err(
                        |payload| {
                            let message = payload
                                .downcast_ref::<&str>()
                                .map(|s| (*s).to_owned())
                                .or_else(|| payload.downcast_ref::<String>().cloned())
                                .unwrap_or_else(|| "non-string panic payload".to_owned());
                            hephaestus_core::HephaestusError::DispatchFailed {
                                message: format!("Moirai inline shard task panicked: {message}"),
                            }
                        },
                    )?;
                }
                Ok(())
            }
            _ => executor
                .scope::<moirai_executor::SyncTask, _>(|scope| {
                    for task in tasks {
                        scope.spawn(move |_| task())?;
                    }
                    Ok(())
                })
                .map_err(|err| hephaestus_core::HephaestusError::DispatchFailed {
                    message: format!("Moirai scoped fan-out failed: {err}"),
                }),
        }
    }
}

impl DispatchExecutor for MoiraiDispatchExecutor {
    fn execute_all<'scope>(&self, tasks: Vec<Box<dyn FnOnce() + Send + 'scope>>) {
        let result = self.try_execute_all(tasks);
        debug_assert!(
            result.is_ok(),
            "MoiraiDispatchExecutor scoped fan-out failed: {result:?}"
        );
    }

    fn try_execute_all<'scope>(
        &self,
        tasks: Vec<Box<dyn FnOnce() + Send + 'scope>>,
    ) -> hephaestus_core::Result<()> {
        Self::execute_scope_on(moirai_executor::global(), tasks)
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

    #[test]
    fn moirai_dispatch_executor_surfaces_panics_and_shutdown_errors() {
        let mut local = moirai_executor::ExecutorBuilder::new()
            .worker_threads(2)
            .build()
            .expect("local hybrid executor");

        let single_err = MoiraiDispatchExecutor::execute_scope_on(
            &local,
            vec![Box::new(|| {
                panic!("inline boom");
            })],
        )
        .expect_err("single-task panic must surface DispatchFailed");
        assert!(
            matches!(
                &single_err,
                hephaestus_core::HephaestusError::DispatchFailed { message }
                    if message.contains("inline boom")
            ),
            "unexpected error: {single_err:?}"
        );

        let multi_err = MoiraiDispatchExecutor::execute_scope_on(
            &local,
            vec![
                Box::new(|| {}),
                Box::new(|| {
                    panic!("shard boom");
                }),
            ],
        )
        .expect_err("multi-task panic must surface DispatchFailed");
        assert!(
            matches!(
                multi_err,
                hephaestus_core::HephaestusError::DispatchFailed { .. }
            ),
            "unexpected error: {multi_err:?}"
        );

        local.shutdown().expect("shutdown local executor");
        let shutdown_err = MoiraiDispatchExecutor::execute_scope_on(
            &local,
            vec![Box::new(|| {}), Box::new(|| {})],
        )
        .expect_err("shut-down executor must surface DispatchFailed");
        assert!(
            matches!(
                &shutdown_err,
                hephaestus_core::HephaestusError::DispatchFailed { message }
                    if message.contains("Moirai scoped fan-out failed")
            ),
            "unexpected error: {shutdown_err:?}"
        );
    }
}
