//! `dream.fs.Watcher`: what changed in a folder or a file, the handle `fs.watch` returns.
//!
//! The system's own notifications (inotify, `FSEvents`, `ReadDirectoryChangesW`) arrive on a thread
//! of `notify`'s. They are sorted into a bounded [queue] the script empties when it likes, there for
//! one file or folder and on a [worker](sort::Worker) for a whole tree. Nothing calls into the script.
//!
//! Changes can be lost: the system drops them under load, and the queue has a limit. A script that
//! keeps a picture of the folder has to know, so a loss is a change of its own, `lost`, in the place
//! where the others would have been: what came before it doesn't matter any more, and what comes
//! after it happened after it.
//!
//! A rename arrives as its old name and then its new one, or as the old one alone when the new one is
//! outside the folder. Nothing says which, so an old name with nothing after it isn't a change to
//! take until its other half has had a moment to arrive. Nobody blocks for that.
//!
//! A file is watched through its folder. Many editors save by writing another file and renaming it
//! over the old one, and a watch on the file itself would follow the old one out of the folder.

mod queue;
mod sort;
#[cfg(feature = "tcp")]
pub(crate) mod source;

use std::cell::RefCell;
use std::ffi::OsString;
use std::path::{Component, Path};
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use notify::{Config, EventKindMask, PollWatcher, RecommendedWatcher, RecursiveMode, WatchPathConfig, Watcher as _};

use crate::bind::{Call, StackResults};
use crate::convert::Exact;
use crate::error::{Error, Result};
use crate::extension::{ExtensionDescriptor, TagPolicy};
use crate::options::Options;
use crate::outcome::Failure;
use crate::stack::{Scope, ValueView};
use crate::userdata::Userdata;

use super::{Outcome, display, done, host_path, path_bytes};
use queue::{Queue, Shared};
use sort::{Filter, Inbox, Sorter, System, Worker};

/// The changes a watcher holds before it gives up on them and says `lost`.
const DEFAULT_LIMIT: usize = 65_536;
/// The events a worker can be behind by, at least. A watcher with a low limit still gets bursts.
const LEAST_INBOX: usize = 4096;
/// The longest `wait`, in milliseconds.
const MAX_WAIT_MS: u32 = 60_000;

/// How `fs.watch` watches.
#[derive(Debug)]
pub(crate) struct WatchOptions {
    recursive: bool,
    follow_links: bool,
    poll: Option<Duration>,
    limit: usize,
    exclude: Vec<OsString>,
}

impl WatchOptions {
    pub(crate) fn read(scope: &impl Scope, options: Option<ValueView<'_>>) -> Result<WatchOptions> {
        const WHAT: &str = "dream.fs.watch";
        let mut watch = WatchOptions {
            recursive: false,
            follow_links: false,
            poll: None,
            limit: DEFAULT_LIMIT,
            exclude: Vec::new(),
        };
        let Some(options) = options.filter(|view| !view.is_nil()) else {
            return Ok(watch);
        };
        Options::read(scope, options, WHAT, |o| {
            watch.recursive = o.or("recursive", false)?;
            watch.follow_links = o.or("followLinks", false)?;
            watch.poll = o
                .optional::<Exact<i64>>("poll")?
                .map(|every| {
                    u32::try_from(every.0).ok().filter(|every| (1..=3_600_000).contains(every)).ok_or_else(|| {
                        Error::runtime(format!("{WHAT}: poll must be from 1 to 3600000 milliseconds, got {}", every.0))
                    })
                })
                .transpose()?
                .map(|every| Duration::from_millis(u64::from(every)));
            if let Some(limit) = o.optional::<Exact<i64>>("limit")? {
                watch.limit =
                    usize::try_from(limit.0).ok().filter(|limit| (1..=1_048_576).contains(limit)).ok_or_else(|| {
                        Error::runtime(format!("{WHAT}: limit must be from 1 to 1048576 changes, got {}", limit.0))
                    })?;
            }
            o.optional_table("exclude", |frame, table| {
                table.for_each_array(frame, |_, _, value| {
                    let name = value.read::<&[u8]>()?;
                    let name = host_path("watch", name)?;
                    let mut parts = name.components();
                    let (Some(Component::Normal(only)), None) = (parts.next(), parts.next()) else {
                        return Err(Error::runtime(format!(
                            "{WHAT}: exclude takes names of files and folders, not paths, got {}",
                            display(path_bytes(&name))
                        )));
                    };
                    watch.exclude.push(only.to_owned());
                    Ok(())
                })
            })?;
            Ok(watch)
        })
    }
}

/// What fills the queue, until it is dropped.
enum Running {
    /// The system's watch, whose own thread sorts.
    Here(#[expect(dead_code, reason = "held until it is dropped, which ends the watch")] System),
    /// A worker, which owns the system's watch.
    There(Arc<Inbox>),
}

impl Drop for Running {
    fn drop(&mut self) {
        if let Running::There(inbox) = self {
            inbox.close();
        }
    }
}

/// An open watch: `None` once closed.
pub(crate) struct Watching {
    running: RefCell<Option<Running>>,
    shared: Arc<Shared>,
    #[cfg(feature = "tcp")]
    source: Rc<source::Source>,
}

impl Watching {
    fn is_open(&self) -> bool {
        self.running.borrow().is_some()
    }

    /// Stops watching and forgets what is queued; true if it was watching.
    fn close(&self) -> bool {
        let running = self.running.borrow_mut().take();
        #[cfg(feature = "tcp")]
        self.source.detach();
        let was_open = running.is_some();
        self.shared.close();
        // Not under the queue's lock, which the thread being stopped may be waiting for.
        drop(running);
        was_open
    }
}

impl crate::runtime::shared::Resource for Watching {
    fn close_for_shutdown(&self) {
        self.close();
    }
}

/// `dream.fs.Watcher`: the changes in one folder or file.
pub struct Watcher {
    /// Shared with the runtime's resource list, so `Runtime::shutdown` closes it.
    watching: Rc<Watching>,
    name: Box<[u8]>,
}

impl std::fmt::Debug for Watcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Watcher")
            .field("name", &display(&self.name))
            .field("open", &self.watching.is_open())
            .finish_non_exhaustive()
    }
}

// SAFETY: a watch of the system's or the inbox of the thread that owns it, a queue and plain data; no
// Lua references. Dropping ends them with no Lua API. Dropping notify's inotify watcher panics only if
// its thread has already died, and nothing this module runs there does that.
unsafe impl Userdata for Watcher {
    const NAME: &'static str = "dream.fs.Watcher";
}

/// `error` as a script sees it.
fn refused(path: &[u8], error: &notify::Error) -> Failure {
    let limit = |what: &str| Failure {
        message: format!("dream.fs.watch: {}: {what}", display(path)).into(),
        kind: "limitReached",
    };
    match &error.kind {
        notify::ErrorKind::Io(error) if TOO_MANY_OPEN.is_some() && error.raw_os_error() == TOO_MANY_OPEN => {
            limit("the system's limit on watchers or open files is reached (on Linux, fs.inotify.max_user_instances)")
        }
        notify::ErrorKind::Io(error) => Failure::new("watch", path, error),
        notify::ErrorKind::PathNotFound => Failure::new("watch", path, &std::io::ErrorKind::NotFound.into()),
        notify::ErrorKind::MaxFilesWatch => limit(
            "the system's limit on watched folders is reached (on Linux, fs.inotify.max_user_watches; on macOS, the limit on open files)",
        ),
        _ => Failure::new("watch", path, &std::io::Error::other(error.to_string())),
    }
}

/// `EMFILE`, which only Unix has.
#[cfg(unix)]
const TOO_MANY_OPEN: Option<i32> = Some(libc::EMFILE);
#[cfg(not(unix))]
const TOO_MANY_OPEN: Option<i32> = None;

/// Sorts events on the system's own thread.
fn sorting(filter: Arc<Filter>, mut sorter: Sorter) -> impl FnMut(notify::Result<notify::Event>) + Send {
    move |event| {
        if let Some(event) = filter.read(event) {
            sorter.sort(event);
        }
    }
}

fn watch(mut system: System, folder: &Path, recursive: bool) -> notify::Result<System> {
    let only = WatchPathConfig::new(RecursiveMode::NonRecursive).with_dereference_symlinks(true);
    system.watch_with(folder, if recursive { sort::tree() } else { only })?;
    Ok(system)
}

impl Watcher {
    /// Starts watching `path`.
    pub(crate) fn open(path: &[u8], options: WatchOptions) -> Result<Outcome<Watcher>> {
        let given = host_path("watch", path)?;
        let metadata = done!(Outcome::of(std::fs::metadata(&given), "watch", path));
        let (folder, file) = if metadata.is_dir() {
            (given.clone(), None)
        } else {
            let host = if options.follow_links {
                done!(Outcome::of(super::canonical(&given), "watch", path))
            } else {
                given.clone()
            };
            let Some(name) = host.file_name() else {
                return Ok(Outcome::Failed(Failure::new("watch", path, &std::io::ErrorKind::InvalidInput.into())));
            };
            let folder = host.parent().filter(|parent| !parent.as_os_str().is_empty()).unwrap_or(Path::new("."));
            (folder.to_path_buf(), Some((name.to_owned(), given.clone())))
        };
        let shared = Arc::new(Shared::new(Queue::new(options.limit, given)));
        let base = std::path::absolute(&folder).unwrap_or_else(|_| folder.clone());
        let filter = Arc::new(Filter {
            ignores_case: sort::ignores_case(&base),
            folder: sort::as_reported(folder.clone()),
            base,
            file,
            exclude: options.exclude,
            polls: options.poll.is_some(),
        });
        let recursive = options.recursive && filter.file.is_none();
        let sorter = Sorter::new(Arc::clone(&shared));
        let config = Config::default().with_follow_symlinks(options.follow_links).with_event_kinds(EventKindMask::CORE);
        let started = match options.poll {
            // Polling looks at everything itself.
            Some(every) => PollWatcher::new(sorting(filter, sorter), config.with_poll_interval(every))
                .map(|system| Box::new(system) as System)
                .and_then(|system| watch(system, &folder, recursive))
                .map(Running::Here),
            None if recursive => {
                let inbox = Arc::new(Inbox::new(options.limit.max(LEAST_INBOX)));
                let (sink, reader) = (Arc::clone(&inbox), Arc::clone(&filter));
                let events = move |event| {
                    if let Some(event) = reader.read(event) {
                        sink.push(event);
                    }
                };
                RecommendedWatcher::new(events, config)
                    .map(|system| Box::new(system) as System)
                    .and_then(|system| watch(system, &folder, true))
                    .and_then(|system| {
                        let worker = Worker::new(Arc::clone(&inbox), filter, sorter, Some(system));
                        // It lists folders, one at a time, and keeps nothing deep on its stack.
                        std::thread::Builder::new()
                            .name("dream.fs.watch".to_owned())
                            .stack_size(256 * 1024)
                            .spawn(|| worker.run())?;
                        Ok(Running::There(inbox))
                    })
            }
            None => RecommendedWatcher::new(sorting(filter, sorter), config)
                .map(|system| Box::new(system) as System)
                .and_then(|system| watch(system, &folder, false))
                .map(Running::Here),
        };
        let running = match started {
            Ok(running) => running,
            Err(error) => return Ok(Outcome::Failed(refused(path, &error))),
        };
        Ok(Outcome::Done(Watcher {
            watching: Rc::new(Watching {
                running: RefCell::new(Some(running)),
                #[cfg(feature = "tcp")]
                source: source::Source::new(&shared),
                shared,
            }),
            name: path.into(),
        }))
    }

    /// The open watch, for the runtime's resource list.
    pub(crate) fn resource(&self) -> std::rc::Weak<dyn crate::runtime::shared::Resource> {
        let watching: Rc<dyn crate::runtime::shared::Resource> = self.watching.clone();
        Rc::downgrade(&watching)
    }

    #[cfg(feature = "tcp")]
    pub(crate) fn watching(&self) -> &Watching {
        &self.watching
    }

    fn require_open(&self, what: &str) -> Result<()> {
        if self.watching.is_open() {
            return Ok(());
        }
        Err(Error::runtime(format!("dream.fs.Watcher.{what}: the watcher is closed")))
    }

    fn next(&self, call: &Call<'_>) -> Result<StackResults> {
        self.require_open("next")?;
        let Some(change) = self.watching.shared.take() else {
            call.push(&())?;
            return Ok(StackResults);
        };
        let mut frame = call.frame();
        let table = frame.push_table(0, 4)?;
        table.raw_set_value(&frame, "kind", change.kind.name())?;
        table.raw_set_value(&frame, "path", path_bytes(&change.path))?;
        if let Some(from) = &change.from {
            table.raw_set_value(&frame, "from", path_bytes(from))?;
        }
        if let Some(message) = &change.message {
            table.raw_set_value(&frame, "message", message.as_str())?;
        }
        frame.release();
        Ok(StackResults)
    }

    fn wait(&self, call: &Call<'_>, milliseconds: Exact<i64>) -> Result<bool> {
        self.require_open("wait")?;
        let milliseconds = u32::try_from(milliseconds.0).ok().filter(|ms| *ms <= MAX_WAIT_MS).ok_or_else(|| {
            Error::runtime(format!(
                "dream.fs.Watcher.wait: milliseconds must be from 0 to {MAX_WAIT_MS}, got {}",
                milliseconds.0
            ))
        })?;
        let mut budget = Duration::from_millis(u64::from(milliseconds));
        // A wait never outlasts the runtime's execution time limit: the watchdog raises once Luau
        // runs again.
        if let Some(remaining) = crate::runtime::watchdog_remaining(call) {
            budget = budget.min(remaining);
        }
        let ready = self.watching.shared.wait(budget);
        crate::runtime::expire_if_due(call);
        Ok(ready)
    }
}

#[cfg(feature = "tcp")]
impl Watching {
    /// What a poller watches: the source, and the queue that makes it readable.
    pub(crate) fn poll_parts(&self) -> Option<(&Rc<source::Source>, &Arc<Shared>)> {
        self.is_open().then_some((&self.source, &self.shared))
    }
}

pub(crate) fn describe_watcher(d: &mut ExtensionDescriptor) {
    d.type_alias("dream_fs_WatchOptions", WATCH_OPTIONS_TYPE);
    d.type_alias("dream_fs_Change", CHANGE_TYPE);
    let mut watcher = d.userdata::<Watcher>(Watcher::NAME);
    watcher.tag(TagPolicy::Never).doc(
        "What changes in one folder or file, queued until the script takes it. Closed by close, when the handle is collected, or when the runtime shuts down.",
    );
    watcher
        .method("next", Watcher::next)
        .signature("(self): dream_fs_Change?")
        .doc("Takes the oldest change, or nil when there is none. It never waits for one.");
    watcher
        .method("wait", Watcher::wait)
        .signature("(self, milliseconds: number): boolean")
        .doc("Waits until there is a change to take, for at most this long (up to 60000); true if there is one.");
    watcher
        .method("close", |w: &Watcher| w.watching.close())
        .signature("(self): boolean")
        .doc("Stops watching and drops the changes not taken; true if it was open.");
    watcher
        .method("isOpen", |w: &Watcher| w.watching.is_open())
        .signature("(self): boolean")
        .doc("Whether the watcher has not been closed.");
    watcher.metamethod("__tostring", |w: &Watcher| {
        let state = if w.watching.is_open() { "open" } else { "closed" };
        format!("dream.fs.Watcher({}, {state})", display(&w.name))
    });
}

const WATCH_OPTIONS_TYPE: &str =
    "{ recursive: boolean?, followLinks: boolean?, exclude: { string }?, poll: number?, limit: number? }";
const CHANGE_TYPE: &str = "{ kind: \"created\" | \"changed\" | \"removed\" | \"renamed\" | \"lost\", path: string, \
    from: string?, message: string? }";
