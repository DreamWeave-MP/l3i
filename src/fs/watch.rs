//! `dream.fs.Watcher`: what changed in a folder or a file, the handle `fs.watch` returns.
//!
//! The system's own notifications (inotify, `FSEvents`, `ReadDirectoryChangesW`) arrive on a thread
//! of `notify`'s, which puts them in a bounded queue the script empties when it likes. Nothing calls
//! into the script.
//!
//! Changes can be lost: the system drops them under load, and the queue has a limit. A script that
//! keeps a picture of the folder has to know, so a loss is a change of its own, `lost`, in the place
//! where the others would have been: what came before it doesn't matter any more, and what comes
//! after it happened after it.
//!
//! Nothing is said of what a new folder holds already: inotify watches one folder at a time, and a new
//! one can be filled first, and everywhere a folder moved in whole is one change. So `next` looks
//! into each folder it reports as created, once the notification thread watches it.
//!
//! A rename arrives as its old name and then its new one, or as the old one alone when the new one is
//! outside the folder. Nothing says which, so an old name with nothing after it isn't a change to
//! take until its other half has had [`HALF`] to arrive. Nobody blocks for that.
//!
//! A file is watched through its folder. Many editors save by writing another file and renaming it
//! over the old one, and a watch on the file itself would follow the old one out of the folder.

use std::cell::RefCell;
use std::collections::{HashSet, VecDeque};
use std::ffi::{OsStr, OsString};
use std::path::{Component, Path, PathBuf};
use std::rc::Rc;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use notify::event::{CreateKind, EventKind, ModifyKind, RenameMode};
use notify::{Config, EventKindMask, PollWatcher, RecommendedWatcher, RecursiveMode, WatchPathConfig};

use crate::bind::{Call, StackResults};
use crate::convert::Exact;
use crate::error::{Error, Result};
use crate::extension::{ExtensionDescriptor, TagPolicy};
use crate::options::Options;
use crate::outcome::Failure;
use crate::stack::{Scope, ValueView};
use crate::userdata::Userdata;

use super::{Outcome, display, done, host_path, path_bytes};

/// The changes a watcher holds before it gives up on them and says `lost`.
const DEFAULT_LIMIT: usize = 65_536;
/// How long the old name of a rename waits for the new one. The system queues them together.
const HALF: Duration = Duration::from_millis(10);
/// The longest `wait`, in milliseconds.
const MAX_WAIT_MS: u32 = 60_000;

/// What happened to a path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Created,
    Changed,
    Removed,
    Renamed,
    Lost,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Created => "created",
            Kind::Changed => "changed",
            Kind::Removed => "removed",
            Kind::Renamed => "renamed",
            Kind::Lost => "lost",
        }
    }
}

/// One change, as `next` returns it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Change {
    kind: Kind,
    path: PathBuf,
    /// The old path of a rename.
    from: Option<PathBuf>,
    /// Why changes were lost, when the system said.
    message: Option<String>,
    /// For the old name of a rename: when to stop expecting the new one.
    half: Option<Instant>,
    /// The number the system gave the rename, where it numbers them.
    rename: Option<usize>,
    /// Whether `path` can be a new folder, with files nothing was said of.
    folder: bool,
}

impl Change {
    fn new(kind: Kind, path: PathBuf) -> Change {
        Change { kind, path, from: None, message: None, half: None, rename: None, folder: false }
    }
}

/// The changes a script hasn't taken yet.
#[derive(Debug)]
struct Queue {
    changes: VecDeque<Change>,
    /// What the queued changes create and don't remove again, so that a file found in a new folder
    /// and reported by the system too is one change.
    created: HashSet<PathBuf>,
    limit: usize,
    root: PathBuf,
}

impl Queue {
    fn new(limit: usize, root: PathBuf) -> Queue {
        Queue { changes: VecDeque::new(), created: HashSet::new(), limit, root }
    }

    /// Adds `change`, or loses everything when there is no room for it. The same file written
    /// again before anyone looked is still one change.
    fn push(&mut self, change: Change) {
        if change.kind == Kind::Changed
            && self.changes.back().is_some_and(|last| last.kind == Kind::Changed && last.path == change.path)
        {
            return;
        }
        if change.kind == Kind::Created && self.created.contains(&change.path) {
            return;
        }
        if self.changes.len() >= self.limit {
            self.lose(None);
            return;
        }
        match change.kind {
            Kind::Created => drop(self.created.insert(change.path.clone())),
            Kind::Removed => drop(self.created.remove(&change.path)),
            Kind::Changed | Kind::Renamed | Kind::Lost => {}
        }
        self.changes.push_back(change);
    }

    /// When the oldest change can be taken, if that isn't yet.
    fn ready_at(&self) -> Option<Instant> {
        if self.changes.len() == 1 { self.changes[0].half } else { None }
    }

    /// Whether there is a change to take.
    fn ready(&self, now: Instant) -> bool {
        !self.changes.is_empty() && self.ready_at().is_none_or(|at| at <= now)
    }

    fn pop(&mut self, now: Instant) -> Option<Change> {
        if !self.ready(now) {
            return None;
        }
        let change = self.changes.pop_front()?;
        if change.kind == Kind::Created {
            self.created.remove(&change.path);
        }
        Some(change)
    }

    /// Puts what was found in a new folder before the changes that came after the folder.
    fn found(&mut self, paths: Vec<PathBuf>) {
        let new: Vec<PathBuf> = paths.into_iter().filter(|path| !self.created.contains(path)).collect();
        if self.changes.len() + new.len() > self.limit {
            self.lose(None);
            return;
        }
        for path in new.into_iter().rev() {
            self.created.insert(path.clone());
            self.changes.push_front(Change { folder: true, ..Change::new(Kind::Created, path) });
        }
    }

    fn clear(&mut self) {
        self.changes.clear();
        self.created.clear();
    }

    /// Forgets what is queued: whoever hears of a loss has to look at everything again.
    fn lose(&mut self, message: Option<String>) {
        // A reason the system gave is not forgotten with the changes it explains.
        let message = message.or_else(|| self.changes.iter_mut().rev().find_map(|change| change.message.take()));
        self.clear();
        let mut lost = Change::new(Kind::Lost, self.root.clone());
        lost.message = message;
        self.changes.push_back(lost);
    }

    /// The old name of a rename, which may be all of it: the new one can be outside the folder.
    fn moved_from(&mut self, path: PathBuf, rename: Option<usize>) {
        self.push(Change { half: Some(Instant::now() + HALF), rename, ..Change::new(Kind::Removed, path) });
    }

    /// The new name of a rename: one change with the old name when that is the last thing queued.
    fn moved_to(&mut self, path: PathBuf, rename: Option<usize>) {
        if let Some(last) = self.changes.back_mut()
            && last.half.is_some()
            && last.rename == rename
        {
            let from = std::mem::take(&mut last.path);
            *last = Change { from: Some(from), ..Change::new(Kind::Renamed, path) };
            return;
        }
        self.push(Change { folder: true, ..Change::new(Kind::Created, path) });
    }
}

/// What of the system's events the script asked for.
#[derive(Debug)]
struct Filter {
    /// The folder the system watches.
    folder: PathBuf,
    /// The one file wanted in it, and the path to report it by.
    file: Option<(OsString, PathBuf)>,
    /// Names whose files and folders, at any depth, are left out.
    exclude: Vec<OsString>,
}

/// Whether two names are one file's, where the system keeps the case it was given but ignores it.
fn same_name(a: &OsStr, b: &OsStr) -> bool {
    if cfg!(any(windows, target_os = "macos")) { a.eq_ignore_ascii_case(b) } else { a == b }
}

impl Filter {
    /// The path to report `path` by, or `None` for one nobody asked about.
    fn wanted(&self, path: PathBuf) -> Option<PathBuf> {
        if let Some((name, reported)) = &self.file {
            let is_file = path.parent() == Some(self.folder.as_path())
                && path.file_name().is_some_and(|found| same_name(found, name));
            return is_file.then(|| reported.clone());
        }
        let inside = path.strip_prefix(&self.folder).unwrap_or(&path);
        let excluded = inside.components().any(|part| match part {
            Component::Normal(part) => self.exclude.iter().any(|name| same_name(part, name)),
            _ => false,
        });
        (!excluded).then_some(path)
    }
}

type Wake = Box<dyn Fn() + Send>;

/// What the notification thread and the script share.
pub(crate) struct Shared {
    queue: Mutex<Queue>,
    filled: Condvar,
    filter: Filter,
    /// Wakes the poller watching this watcher.
    wake: Mutex<Option<Wake>>,
}

impl Shared {
    fn queue(&self) -> MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }

    #[cfg(feature = "tcp")]
    pub(crate) fn ready(&self, now: Instant) -> bool {
        self.queue().ready(now)
    }

    #[cfg(feature = "tcp")]
    pub(crate) fn ready_at(&self) -> Option<Instant> {
        self.queue().ready_at()
    }

    #[cfg(feature = "tcp")]
    pub(crate) fn set_wake(&self, wake: Option<Wake>) {
        *self.wake.lock().unwrap_or_else(PoisonError::into_inner) = wake;
    }

    /// Takes one event of the system's, on its thread.
    fn take(&self, event: notify::Result<notify::Event>) {
        {
            let mut queue = self.queue();
            match event {
                Err(error) => queue.lose(Some(error.to_string())),
                Ok(event) if event.need_rescan() => queue.lose(None),
                Ok(event) => self.sort(&mut queue, event),
            }
            if queue.changes.is_empty() {
                return;
            }
        }
        self.filled.notify_all();
        if let Some(wake) = &*self.wake.lock().unwrap_or_else(PoisonError::into_inner) {
            wake();
        }
    }

    fn sort(&self, queue: &mut Queue, event: notify::Event) {
        let rename = event.tracker();
        let mut paths = event.paths.into_iter();
        // The system reports both halves before it reports them together, and the halves were joined
        // or taken by then.
        if matches!(event.kind, EventKind::Modify(ModifyKind::Name(RenameMode::Both))) {
            return;
        }
        let Some(path) = paths.next().and_then(|path| self.filter.wanted(path)) else {
            return;
        };
        match event.kind {
            EventKind::Create(kind) => {
                queue.push(Change { folder: kind != CreateKind::File, ..Change::new(Kind::Created, path) });
            }
            EventKind::Remove(_) => queue.push(Change::new(Kind::Removed, path)),
            EventKind::Modify(ModifyKind::Name(RenameMode::From)) => queue.moved_from(path, rename),
            EventKind::Modify(ModifyKind::Name(RenameMode::To)) => queue.moved_to(path, rename),
            // A name came or went, and the system doesn't say which.
            EventKind::Modify(ModifyKind::Name(_)) => {
                let there = std::fs::symlink_metadata(&path).is_ok();
                let kind = if there { Kind::Created } else { Kind::Removed };
                queue.push(Change { folder: there, ..Change::new(kind, path) });
            }
            EventKind::Modify(_) | EventKind::Any => queue.push(Change::new(Kind::Changed, path)),
            EventKind::Access(_) | EventKind::Other => {}
        }
    }
}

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

/// The system's watch, and what it fills: `None` once closed.
pub(crate) struct Watching {
    system: RefCell<Option<Box<dyn notify::Watcher + Send>>>,
    shared: Arc<Shared>,
    /// Whether `next` looks into new folders.
    looks: bool,
    #[cfg(feature = "tcp")]
    source: Rc<super::watch_source::Source>,
}

impl Watching {
    fn is_open(&self) -> bool {
        self.system.borrow().is_some()
    }

    /// Queues what `folder` holds already. Called once its creation was taken, with no lock held.
    fn look_into(&self, folder: &Path) {
        // A link to a folder is no new folder, and can lead back to this one.
        if !std::fs::symlink_metadata(folder).is_ok_and(|found| found.is_dir()) {
            return;
        }
        // Answered by the notification thread between two batches of events, so the folder is
        // watched by now, and what is made in it after this look is reported.
        if let Some(system) = &*self.system.borrow() {
            // The answer itself is nothing new, and neither is a failure to give one.
            let _ = system.watched_paths();
        }
        // One that is gone again, or can't be read, has nothing to tell.
        let Ok(entries) = std::fs::read_dir(folder) else {
            return;
        };
        let paths = entries.filter_map(|entry| self.shared.filter.wanted(entry.ok()?.path())).collect();
        self.shared.queue().found(paths);
    }

    /// Stops watching and forgets what is queued; true if it was watching.
    fn close(&self) -> bool {
        let system = self.system.borrow_mut().take();
        #[cfg(feature = "tcp")]
        self.source.detach();
        // Not under the queue's lock, which the thread being stopped may be waiting for.
        let was_open = system.is_some();
        drop(system);
        self.shared.queue().clear();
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

// SAFETY: a watch of the system's, a queue and plain data; no Lua references. Dropping stops the
// watch and its thread, with no Lua API.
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
        notify::ErrorKind::Io(error) if cfg!(unix) && error.raw_os_error() == Some(TOO_MANY_OPEN) => {
            limit("the system's limit on watchers or open files is reached (on Linux, fs.inotify.max_user_instances)")
        }
        notify::ErrorKind::Io(error) => Failure::new("watch", path, error),
        notify::ErrorKind::PathNotFound => Failure::new("watch", path, &std::io::ErrorKind::NotFound.into()),
        notify::ErrorKind::MaxFilesWatch => {
            limit("the system's limit on watched folders is reached (on Linux, fs.inotify.max_user_watches)")
        }
        _ => Failure::new("watch", path, &std::io::Error::other(error.to_string())),
    }
}

/// `EMFILE`, the same number on every Unix.
const TOO_MANY_OPEN: i32 = 24;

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
        let recursive = options.recursive && file.is_none();
        let shared = Arc::new(Shared {
            queue: Mutex::new(Queue::new(options.limit, given)),
            filled: Condvar::new(),
            filter: Filter { folder: folder.clone(), file, exclude: options.exclude },
            wake: Mutex::new(None),
        });

        let config = Config::default().with_follow_symlinks(options.follow_links).with_event_kinds(EventKindMask::CORE);
        let sink = Arc::clone(&shared);
        let events = move |event| sink.take(event);
        let system: notify::Result<Box<dyn notify::Watcher + Send>> = match options.poll {
            Some(every) => <PollWatcher as notify::Watcher>::new(events, config.with_poll_interval(every))
                .map(|system| Box::new(system) as _),
            None => <RecommendedWatcher as notify::Watcher>::new(events, config).map(|system| Box::new(system) as _),
        };
        let mode = if recursive { RecursiveMode::Recursive } else { RecursiveMode::NonRecursive };
        let started = system.and_then(|mut system| {
            system.watch_with(&folder, WatchPathConfig::new(mode).with_dereference_symlinks(true))?;
            Ok(system)
        });
        let system = match started {
            Ok(system) => system,
            Err(error) => return Ok(Outcome::Failed(refused(path, &error))),
        };
        Ok(Outcome::Done(Watcher {
            watching: Rc::new(Watching {
                system: RefCell::new(Some(system)),
                looks: recursive && options.poll.is_none(),
                #[cfg(feature = "tcp")]
                source: super::watch_source::Source::new(&shared),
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
        // Alone in its statement: the lock must be gone before `look_into` takes it.
        let change = self.watching.shared.queue().pop(Instant::now());
        let Some(change) = change else {
            call.push(&())?;
            return Ok(StackResults);
        };
        if change.folder && self.watching.looks {
            self.watching.look_into(&change.path);
        }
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

    fn wait(&self, milliseconds: Exact<i64>) -> Result<bool> {
        self.require_open("wait")?;
        let milliseconds = u32::try_from(milliseconds.0).ok().filter(|ms| *ms <= MAX_WAIT_MS).ok_or_else(|| {
            Error::runtime(format!(
                "dream.fs.Watcher.wait: milliseconds must be from 0 to {MAX_WAIT_MS}, got {}",
                milliseconds.0
            ))
        })?;
        let deadline = Instant::now() + Duration::from_millis(u64::from(milliseconds));
        let shared = &self.watching.shared;
        let mut queue = shared.queue();
        loop {
            let now = Instant::now();
            if queue.ready(now) {
                return Ok(true);
            }
            if now >= deadline {
                return Ok(false);
            }
            let until = queue.ready_at().map_or(deadline, |at| at.min(deadline));
            let waited = shared.filled.wait_timeout(queue, until - now);
            queue = waited.unwrap_or_else(PoisonError::into_inner).0;
        }
    }
}

#[cfg(feature = "tcp")]
impl Watching {
    /// What a poller watches: the source, and the queue that makes it readable.
    pub(crate) fn poll_parts(&self) -> Option<(&Rc<super::watch_source::Source>, &Arc<Shared>)> {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn queue(limit: usize) -> Queue {
        Queue::new(limit, PathBuf::from("root"))
    }

    fn kinds(queue: &Queue) -> Vec<(&'static str, &str)> {
        queue.changes.iter().map(|change| (change.kind.name(), change.path.to_str().unwrap())).collect()
    }

    #[test]
    fn a_full_queue_is_one_loss_and_goes_on_from_there() {
        let mut queue = queue(2);
        for name in ["a", "b", "c"] {
            queue.push(Change::new(Kind::Created, name.into()));
        }
        assert_eq!(kinds(&queue), [("lost", "root")]);
        queue.push(Change::new(Kind::Created, "d".into()));
        assert_eq!(kinds(&queue), [("lost", "root"), ("created", "d")]);
    }

    #[test]
    fn a_loss_keeps_the_reason_an_earlier_one_gave() {
        let mut queue = queue(4);
        queue.lose(Some("the reason".to_owned()));
        queue.push(Change::new(Kind::Created, "a".into()));
        queue.lose(None);
        assert_eq!(queue.changes.len(), 1);
        assert_eq!(queue.changes[0].message.as_deref(), Some("the reason"));
    }

    #[test]
    fn the_halves_of_a_rename_are_one_change_only_side_by_side() {
        let mut queue = queue(8);
        queue.moved_from("old".into(), Some(1));
        queue.moved_to("new".into(), Some(1));
        assert_eq!(kinds(&queue), [("renamed", "new")]);
        assert_eq!(queue.changes[0].from.as_deref(), Some(Path::new("old")));
        // One file moved out of the folder and another into it are not one rename.
        queue.moved_from("out".into(), Some(2));
        queue.moved_to("in".into(), Some(3));
        queue.push(Change::new(Kind::Removed, "gone".into()));
        queue.moved_to("other".into(), None);
        assert_eq!(
            kinds(&queue),
            [("renamed", "new"), ("removed", "out"), ("created", "in"), ("removed", "gone"), ("created", "other")]
        );
    }

    #[test]
    fn an_old_name_alone_waits_for_the_new_one_and_holds_nothing_else_up() {
        let mut queue = queue(8);
        let now = Instant::now();
        queue.push(Change::new(Kind::Changed, "before".into()));
        queue.moved_from("old".into(), Some(1));
        assert_eq!(queue.pop(now).unwrap().path, Path::new("before"));
        assert!(!queue.ready(now) && queue.pop(now).is_none());
        let later = queue.ready_at().unwrap();
        assert!(later > now);
        assert_eq!(queue.pop(later).unwrap().kind, Kind::Removed);
        queue.moved_from("out".into(), Some(2));
        queue.push(Change::new(Kind::Created, "next".into()));
        assert_eq!(queue.pop(now).unwrap().path, Path::new("out"));
    }

    #[test]
    fn what_a_new_folder_held_comes_next_and_once() {
        let mut queue = queue(4);
        let now = Instant::now();
        for name in ["new", "new/b", "after"] {
            queue.push(Change::new(Kind::Created, name.into()));
        }
        assert_eq!(queue.pop(now).unwrap().path, Path::new("new"));
        queue.found(vec!["new/a".into(), "new/b".into()]);
        queue.push(Change::new(Kind::Created, "new/a".into()));
        assert_eq!(kinds(&queue), [("created", "new/a"), ("created", "new/b"), ("created", "after")]);
        // Made again after it was removed, it is new again.
        queue.push(Change::new(Kind::Removed, "new/a".into()));
        queue.limit = 8;
        queue.push(Change::new(Kind::Created, "new/a".into()));
        assert_eq!(queue.changes.len(), 5);
        queue.limit = 5;
        queue.found(vec!["more".into()]);
        assert_eq!(kinds(&queue), [("lost", "root")]);
    }

    #[test]
    fn writes_to_one_file_join_and_other_files_part_them() {
        let mut queue = queue(8);
        for name in ["a", "a", "b", "a"] {
            queue.push(Change::new(Kind::Changed, name.into()));
        }
        assert_eq!(kinds(&queue), [("changed", "a"), ("changed", "b"), ("changed", "a")]);
    }

    #[test]
    fn a_filter_leaves_out_names_at_any_depth_and_never_the_folders_above() {
        let filter = Filter { folder: "target/app".into(), file: None, exclude: vec!["target".into(), ".git".into()] };
        assert!(filter.wanted("target/app/src/main.jsl".into()).is_some());
        assert!(filter.wanted("target/app/targets".into()).is_some());
        assert!(filter.wanted("target/app/deep/target/debug/x".into()).is_none());
        assert!(filter.wanted("target/app/.git".into()).is_none());
    }

    #[test]
    fn a_file_is_reported_as_it_was_named_and_its_neighbours_are_not() {
        let file = Some(("settings.toml".into(), PathBuf::from("settings.toml")));
        let filter = Filter { folder: ".".into(), file, exclude: Vec::new() };
        assert_eq!(filter.wanted("./settings.toml".into()), Some("settings.toml".into()));
        assert_eq!(filter.wanted("./settings.toml~".into()), None);
        assert_eq!(filter.wanted("./sub/settings.toml".into()), None);
    }
}
