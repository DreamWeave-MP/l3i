//! A watcher as a `@dream/tcp` poller source: readable while it has a change to take.
//!
//! Watching it hands the poller's waker to the queue. The notification thread adds a change before
//! it looks for the waker, and the poller scans every source like this one before it sleeps, so a
//! change either wakes the poller or is seen by that scan.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use crate::error::{Error, Result};
use crate::stack::ValueView;
use crate::tcp::poller::{Core, READ, Synthetic, Target, Watch, Watchable};
use crate::tcp::socket::READABLE;

use super::Watcher;
use super::queue::Shared;

/// The watcher's side of a watch.
pub(crate) struct Source {
    watch: RefCell<Option<Watch>>,
    shared: Arc<Shared>,
}

impl Source {
    pub(crate) fn new(shared: &Arc<Shared>) -> Rc<Source> {
        Rc::new(Source { watch: RefCell::new(None), shared: Arc::clone(shared) })
    }

    /// Releases the watch, if any. Idempotent.
    pub(crate) fn detach(&self) {
        let watch = self.watch.borrow_mut().take();
        self.shared.set_wake(None);
        if let Some(watch) = watch
            && let Some(core) = watch.poller.upgrade()
        {
            core.release(watch.slot);
        }
    }
}

impl Drop for Source {
    fn drop(&mut self) {
        self.detach();
    }
}

impl Watchable for Source {
    fn watch_cell(&self) -> &RefCell<Option<Watch>> {
        &self.watch
    }

    fn register(&self, core: &Core, _: mio::Token) -> std::io::Result<()> {
        let waker = core.waker()?;
        self.shared.set_wake(Some(Box::new(move || {
            // The poller is going away, and nobody is left to wake.
            let _ = waker.wake();
        })));
        Ok(())
    }

    fn deregister(&self, _: &Core) {
        self.shared.set_wake(None);
    }
}

/// What the poller reports for a watcher.
struct Queued(Arc<Shared>);

impl Synthetic for Queued {
    fn reportable(&self, _: u8, interest: u8, now: Instant) -> u8 {
        if interest & READ != 0 && self.0.ready(now) { READABLE } else { 0 }
    }

    fn deadline(&self) -> Option<Instant> {
        self.0.ready_at()
    }
}

/// The poller's target for a watcher handle, or `None` when `handle` is not one.
pub(crate) fn watch_target(handle: ValueView<'_>) -> Option<Result<Target>> {
    let watcher = crate::userdata::receiver::<Watcher>(handle)?;
    let Some((source, shared)) = watcher.watching().poll_parts() else {
        return Some(Err(Error::runtime("dream.tcp.Poller.watch: the dream.fs.Watcher is closed")));
    };
    Some(Ok(Target {
        source: Rc::clone(source) as Rc<dyn Watchable>,
        ready: Rc::new(Cell::new(0)),
        read_only: true,
        latent: false,
        synthetic: Some(Rc::new(Queued(Arc::clone(shared)))),
    }))
}
