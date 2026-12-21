//! From the system's events to changes.
//!
//! [`Filter`] reads an event on the system's thread, with no lock held, and drops what nobody asked
//! about. [`Sorter`] queues what is left. That is all of it for one file or one folder.
//!
//! Below a folder it takes more: nothing is said of what a new folder holds already. inotify watches
//! one folder at a time, so a new one can be filled first, and on every system a folder moved in
//! whole is one event. So a [`Worker`] on a thread of its own looks into the new folders of each
//! batch of events before it takes the next. It can wait there for as long as the system takes, and
//! the script never does.

use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::ffi::{OsStr, OsString};
use std::io::ErrorKind;
use std::ops::Bound;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use notify::event::{CreateKind, EventKind, ModifyKind, RenameMode};
use notify::{RecursiveMode, WatchPathConfig};

use super::queue::{Change, Kind, Shared};

pub(super) type System = Box<dyn notify::Watcher + Send>;

/// How long what a look reported keeps the system's report of it out of the queue. The system says
/// it a moment later, if at all: only of what came after it watched the folder.
const FOUND_FOR: Duration = Duration::from_secs(2);
/// The shortest time between two walks of the whole tree after the system dropped events.
const REWATCH_EVERY: Duration = Duration::from_secs(1);

/// What the system said of one path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum What {
    /// `folder`: whether it can be one.
    Created {
        folder: bool,
    },
    Changed,
    Removed,
    MovedFrom,
    MovedTo,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Event {
    Path {
        what: What,
        path: PathBuf,
        rename: Option<usize>,
    },
    /// One name of a rename that nobody asked about.
    Unpair,
    /// The system dropped events, and why if it said. Folders it should have watched meanwhile may
    /// not be.
    Overflow(Option<String>),
    /// The worker fell behind and dropped events itself. The system watched what it was told of.
    Dropped,
    /// The system failed in a way it can't say where.
    Failed(String),
    /// A part of the tree can't be watched or looked at, which the system can say again at every look.
    Unreadable(Option<PathBuf>, String),
    /// The watched folder was removed or has another name.
    Gone,
}

/// What of the system's events the script asked for.
#[derive(Debug)]
pub(super) struct Filter {
    /// The folder the system watches, as it reports it.
    pub(super) folder: PathBuf,
    /// The folder from the root, for looking at what is in it whatever the working directory is now.
    pub(super) base: PathBuf,
    /// The one file wanted in it, and the path to report it by.
    pub(super) file: Option<(OsString, PathBuf)>,
    /// Names whose files and folders, at any depth, are left out.
    pub(super) exclude: Vec<OsString>,
    pub(super) polls: bool,
    /// Whether two names that differ in case are one file's in the folder.
    pub(super) ignores_case: bool,
}

/// Whether names in `folder` are one file's whatever their case. They are by default on macOS and
/// Windows, but a volume or a folder can say otherwise, so it is asked: macOS says it of each
/// volume, and elsewhere a name in it is looked for with its case changed. Nothing is made to ask.
pub(super) fn ignores_case(folder: &Path) -> bool {
    if !cfg!(any(windows, target_os = "macos")) {
        return false;
    }
    #[cfg(target_os = "macos")]
    if let Ok(name) = std::ffi::CString::new(std::os::unix::ffi::OsStrExt::as_bytes(folder.as_os_str())) {
        // SAFETY: the call only reads the path, which ends as C's strings do.
        match unsafe { libc::pathconf(name.as_ptr(), libc::_PC_CASE_SENSITIVE) } {
            0 => return true,
            1 => return false,
            _ => {}
        }
    }
    let names: Vec<OsString> = std::fs::read_dir(folder)
        .map(|entries| entries.flatten().take(64).map(|entry| entry.file_name()).collect())
        .unwrap_or_default();
    let swapped = |name: &str| -> String {
        name.chars()
            .map(|c| if c.is_ascii_lowercase() { c.to_ascii_uppercase() } else { c.to_ascii_lowercase() })
            .collect()
    };
    for name in &names {
        let Some(name) = name.to_str() else { continue };
        let other = swapped(name);
        // A name with no letters can't tell, and neither can one whose other spelling is a neighbour.
        if other == name || names.iter().any(|neighbour| *neighbour == *other) {
            continue;
        }
        return std::fs::symlink_metadata(folder.join(other)).is_ok();
    }
    // An empty folder answers through its own name, from the folder it is in.
    if let (Some(parent), Some(name)) = (folder.parent(), folder.file_name().and_then(OsStr::to_str))
        && swapped(name) != name
        && std::fs::symlink_metadata(folder).is_ok()
    {
        return std::fs::symlink_metadata(parent.join(swapped(name))).is_ok();
    }
    true
}

/// The path of `name` in `folder`, with the separators the system's events have on Windows: those
/// the script used, when it used only one kind.
fn inside(folder: &Path, name: &OsStr) -> PathBuf {
    let path = folder.join(name);
    if cfg!(windows)
        && let (Some(above), Some(whole)) = (folder.to_str(), path.to_str())
        && above.contains('/')
        && !above.contains('\\')
    {
        return whole.replace('\\', "/").into();
    }
    path
}

/// `folder` as notify reports it on Windows: after a `\\?\` or `\\.\` prefix, every separator one
/// kind, `/` if that is all the path had and `\` otherwise.
pub(super) fn as_reported(folder: PathBuf) -> PathBuf {
    if !cfg!(windows) {
        return folder;
    }
    let Some(text) = folder.to_str() else { return folder };
    let separator = if text.contains('/') && !text.contains('\\') { '/' } else { '\\' };
    let prefix = text.char_indices().nth(3).filter(|_| {
        let mut chars = text.chars();
        let separator = |c: Option<char>| matches!(c, Some('/' | '\\'));
        separator(chars.next())
            && separator(chars.next())
            && matches!(chars.next(), Some('?' | '.'))
            && separator(chars.next())
    });
    let start = prefix.map_or(0, |(at, _)| at + 1);
    let rest: String = text[start..].chars().map(|c| if matches!(c, '/' | '\\') { separator } else { c }).collect();
    format!("{}{rest}", &text[..start]).into()
}

impl Filter {
    fn same_name(&self, a: &OsStr, b: &OsStr) -> bool {
        if a == b || !self.ignores_case {
            return a == b;
        }
        if a.is_ascii() && b.is_ascii() {
            return a.eq_ignore_ascii_case(b);
        }
        a.to_string_lossy().to_lowercase() == b.to_string_lossy().to_lowercase()
    }

    /// Where `path`, as the system reported it, is from the root.
    fn on_disk(&self, path: &Path) -> PathBuf {
        path.strip_prefix(&self.folder).map_or_else(|_| path.to_path_buf(), |rest| self.base.join(rest))
    }

    /// Whether `path` is there under that very name. Where names ignore case, the old name of a
    /// rename that changed only its case is there too, to everything but this.
    fn there(&self, path: &Path) -> bool {
        let path = self.on_disk(path);
        let Ok(found) = std::fs::symlink_metadata(&path) else { return false };
        if !self.ignores_case {
            return true;
        }
        let name = path.file_name();
        // The name the system keeps, which `canonicalize` gives; through a link it gives the target's.
        if !found.is_symlink()
            && let Ok(real) = std::fs::canonicalize(&path)
        {
            return real.file_name() == name;
        }
        let entries = path.parent().map(std::fs::read_dir);
        entries.and_then(Result::ok).is_some_and(|mut entries| {
            entries.any(|entry| entry.is_ok_and(|entry| Some(entry.file_name().as_os_str()) == name))
        })
    }

    /// The path to report `path` by, or `None` for one nobody asked about.
    fn reported(&self, path: PathBuf) -> Option<PathBuf> {
        if let Some((name, reported)) = &self.file {
            let is_file = path.parent() == Some(self.folder.as_path())
                && path.file_name().is_some_and(|found| self.same_name(found, name));
            return is_file.then(|| reported.clone());
        }
        let below = path.strip_prefix(&self.folder).unwrap_or(&path);
        let excluded = below.components().any(|part| match part {
            Component::Normal(part) => self.exclude.iter().any(|name| self.same_name(part, name)),
            _ => false,
        });
        (!excluded).then_some(path)
    }

    /// What an event of the system's says, if anyone asked.
    pub(super) fn read(&self, event: notify::Result<notify::Event>) -> Option<Event> {
        let event = match event {
            Ok(event) => event,
            Err(error) => {
                let message = error.to_string();
                let gone = match &error.kind {
                    notify::ErrorKind::PathNotFound => true,
                    notify::ErrorKind::Io(error) => error.kind() == ErrorKind::NotFound,
                    _ => false,
                };
                // An error of one path is a folder the system can't watch or look into: inotify says
                // so of each such folder as it walks the tree, polling at every look. One gone before
                // it was looked at is no failure, and its removal is said, if it was there to say.
                return match error.paths.into_iter().next() {
                    Some(_) if gone => None,
                    Some(path) => Some(Event::Unreadable(Some(self.reported(path)?), message)),
                    None if self.polls => Some(Event::Unreadable(None, message)),
                    None => Some(Event::Failed(message)),
                };
            }
        };
        if event.need_rescan() {
            return Some(Event::Overflow(event.info().map(str::to_owned)));
        }
        let rename = event.tracker();
        let path = event.paths.into_iter().next()?;
        let what = match event.kind {
            // Both halves were reported before they are reported together.
            EventKind::Modify(ModifyKind::Name(RenameMode::Both)) => return None,
            EventKind::Create(kind) => What::Created { folder: kind != CreateKind::File },
            // FSEvents can report a file removed and made again as one event, which notify gives as
            // made and then removed. Not the watched folder's own, which ends the watch.
            EventKind::Remove(_) if cfg!(target_os = "macos") && path != self.folder && self.there(&path) => {
                What::Changed
            }
            EventKind::Remove(_) => What::Removed,
            EventKind::Modify(ModifyKind::Name(RenameMode::From)) => What::MovedFrom,
            EventKind::Modify(ModifyKind::Name(RenameMode::To)) => What::MovedTo,
            // FSEvents names each side of a rename and not which side it is: the old name is the one
            // no longer there. The two arrive side by side, so the queue joins them as it joins
            // inotify's.
            EventKind::Modify(ModifyKind::Name(_)) if self.there(&path) => What::MovedTo,
            EventKind::Modify(ModifyKind::Name(_)) => What::MovedFrom,
            EventKind::Modify(_) | EventKind::Any => What::Changed,
            EventKind::Access(_) | EventKind::Other => return None,
        };
        if path == self.folder {
            match what {
                What::Removed | What::MovedFrom => return Some(Event::Gone),
                What::Changed if self.file.is_none() => {}
                // It was there before the watch, whatever FSEvents remembers of it.
                _ => return None,
            }
        }
        match self.reported(path) {
            Some(path) => Some(Event::Path { what, path, rename }),
            None => matches!(what, What::MovedFrom | What::MovedTo).then_some(Event::Unpair),
        }
    }
}

/// Queues changes.
pub(super) struct Sorter {
    pub(super) shared: Arc<Shared>,
    /// What was already said to be unreadable, and of what path, until that is removed.
    unreadable: HashSet<(Option<PathBuf>, String)>,
    /// Whether the watched folder is gone. What the system goes on to say is of a folder of
    /// another name.
    gone: bool,
}

impl Sorter {
    pub(super) fn new(shared: Arc<Shared>) -> Sorter {
        Sorter { shared, unreadable: HashSet::new(), gone: false }
    }

    /// Queues what `event` says. The answer is the old name, for the new name of a rename.
    pub(super) fn sort(&mut self, event: Event) -> Option<PathBuf> {
        if self.gone {
            return None;
        }
        match event {
            Event::Path { what, path, rename } => {
                if matches!(what, What::Removed | What::MovedFrom) && !self.unreadable.is_empty() {
                    self.unreadable.retain(|(at, _)| !at.as_ref().is_some_and(|at| at.starts_with(&path)));
                }
                self.shared.fill(|queue| {
                    // FSEvents says all that was lately done to a path at once, in a set order: made,
                    // renamed, changed, removed. The rename is the news, and what came with it of a name
                    // now gone is not.
                    if cfg!(target_os = "macos") {
                        match what {
                            What::Created { .. } => {
                                queue.created_for_now(path);
                                return None;
                            }
                            What::MovedFrom | What::MovedTo => queue.take_back(&path),
                            What::Changed | What::Removed => {}
                        }
                    }
                    // Nothing else can be said of a name that has just left: elsewhere, it is gone.
                    if matches!(what, What::Changed | What::Removed) && queue.is_leaving(&path) {
                        return None;
                    }
                    let kind = match what {
                        What::MovedTo => return queue.moved_to(path, rename),
                        What::MovedFrom => {
                            queue.moved_from(path, rename);
                            return None;
                        }
                        What::Created { .. } => Kind::Created,
                        What::Changed => Kind::Changed,
                        What::Removed => Kind::Removed,
                    };
                    queue.push(Change::new(kind, path));
                    None
                })
            }
            Event::Unpair => {
                self.shared.fill(super::queue::Queue::unpair);
                None
            }
            Event::Overflow(message) => {
                self.shared.fill(|queue| queue.lose(message));
                None
            }
            Event::Dropped => {
                self.shared.fill(|queue| queue.lose(None));
                None
            }
            Event::Failed(message) => {
                self.shared.fill(|queue| queue.lose(Some(message)));
                None
            }
            Event::Unreadable(path, message) => {
                if self.unreadable.insert((path, message.clone())) {
                    self.shared.fill(|queue| {
                        let root = queue.root().to_path_buf();
                        queue.push(Change::lost(root, Some(message)))
                    });
                }
                None
            }
            Event::Gone => {
                self.gone = true;
                self.shared.fill(|queue| {
                    let root = queue.root().to_path_buf();
                    queue.push(Change::new(Kind::Removed, root))
                });
                None
            }
        }
    }
}

/// The events a worker hasn't come to yet.
#[derive(Debug)]
pub(super) struct Inbox {
    state: Mutex<Waiting>,
    filled: Condvar,
    limit: usize,
}

#[derive(Debug, Default)]
struct Waiting {
    events: VecDeque<Event>,
    closed: bool,
}

impl Inbox {
    pub(super) fn new(limit: usize) -> Inbox {
        Inbox { state: Mutex::default(), filled: Condvar::new(), limit }
    }

    fn state(&self) -> MutexGuard<'_, Waiting> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(super) fn push(&self, event: Event) {
        let mut state = self.state();
        if state.closed {
            return;
        }
        if matches!(event, Event::Path { what: What::Changed, .. }) && state.events.back() == Some(&event) {
            return;
        }
        let was_empty = state.events.is_empty();
        let mut dead = VecDeque::new();
        if state.events.len() >= self.limit {
            dead = std::mem::replace(&mut state.events, VecDeque::from([Event::Dropped]));
        }
        state.events.push_back(event);
        drop(state);
        drop(dead);
        // The worker sleeps only on an empty inbox.
        if was_empty {
            self.filled.notify_one();
        }
    }

    /// Takes every event, waiting for one until `until` or for ever; `None` once closed.
    fn take(&self, until: Option<Instant>) -> Option<VecDeque<Event>> {
        let mut state = self.state();
        while state.events.is_empty() && !state.closed {
            state = match until {
                None => self.filled.wait(state).unwrap_or_else(PoisonError::into_inner),
                Some(until) => {
                    let now = Instant::now();
                    if now >= until {
                        break;
                    }
                    self.filled.wait_timeout(state, until - now).unwrap_or_else(PoisonError::into_inner).0
                }
            };
        }
        (!state.closed).then(|| std::mem::take(&mut state.events))
    }

    fn is_closed(&self) -> bool {
        self.state().closed
    }

    /// Ends the worker, which is not waited for: it may be waiting for the system.
    pub(super) fn close(&self) {
        let mut state = self.state();
        state.closed = true;
        let dead = std::mem::take(&mut state.events);
        drop(state);
        drop(dead);
        self.filled.notify_one();
    }
}

/// When the tree is to be watched again after the system dropped events.
#[derive(Debug)]
struct Rewatch {
    due: bool,
    /// Why events were dropped: said once the tree is watched again, so that what follows the loss
    /// was all watched.
    reason: Option<String>,
    /// The earliest time for it: a walk of a big tree is long, and makes the system drop more.
    not_before: Instant,
}

/// Sorts the events of a whole tree.
pub(super) struct Worker {
    pub(super) inbox: Arc<Inbox>,
    pub(super) filter: Arc<Filter>,
    pub(super) sorter: Sorter,
    /// The system's watch, which ends with the worker.
    pub(super) system: Option<System>,
    /// What was reported as created lately: by a look, which the system may report too, or by the
    /// system, which a look then needn't.
    found: BTreeMap<PathBuf, Found>,
    /// New folders to look into once this batch of events is sorted.
    pending: BTreeSet<PathBuf>,
    /// New folders that were gone before a look: under another name, they still need one.
    unseen: BTreeSet<PathBuf>,
    /// The old name of the last rename, which what follows is to find under the new one.
    leaving_from: Option<PathBuf>,
    /// The new folders in what is being renamed, pending or unseen.
    leaving: Vec<PathBuf>,
    /// What was found in what is being renamed.
    leaving_found: Vec<(PathBuf, Found)>,
    rewatch: Rewatch,
    forgot: Instant,
}

/// When a path was reported as created, by whom, and whether a look listed what it holds.
#[derive(Clone, Copy, Debug)]
struct Found {
    at: Instant,
    listed: bool,
    /// Whether the system has said it.
    said: bool,
    /// Whether it can be a folder.
    folder: bool,
}

/// The paths in `paths` that are `folder` or below it, taken out.
fn take_below(paths: &mut BTreeMap<PathBuf, Found>, folder: &Path) -> Vec<(PathBuf, Found)> {
    // Paths order by their parts, so a folder and all below it are side by side.
    let below: Vec<PathBuf> = paths
        .range::<Path, _>((Bound::Included(folder), Bound::Unbounded))
        .map(|(path, _)| path)
        .take_while(|path| path.starts_with(folder))
        .cloned()
        .collect();
    below.into_iter().filter_map(|path| paths.remove_entry(&path)).collect()
}

fn take_below_set(paths: &mut BTreeSet<PathBuf>, folder: &Path) -> Vec<PathBuf> {
    let below: Vec<PathBuf> = paths
        .range::<Path, _>((Bound::Included(folder), Bound::Unbounded))
        .take_while(|path| path.starts_with(folder))
        .cloned()
        .collect();
    for path in &below {
        paths.remove(path);
    }
    below
}

impl Worker {
    pub(super) fn new(inbox: Arc<Inbox>, filter: Arc<Filter>, sorter: Sorter, system: Option<System>) -> Worker {
        let now = Instant::now();
        Worker {
            inbox,
            filter,
            sorter,
            system,
            found: BTreeMap::new(),
            pending: BTreeSet::new(),
            unseen: BTreeSet::new(),
            leaving_from: None,
            leaving: Vec::new(),
            leaving_found: Vec::new(),
            rewatch: Rewatch { due: false, reason: None, not_before: now },
            forgot: now,
        }
    }

    pub(super) fn run(mut self) {
        loop {
            let until = self.rewatch.due.then_some(self.rewatch.not_before);
            let Some(events) = self.inbox.take(until) else { return };
            for event in events {
                if self.sorter.gone || self.inbox.is_closed() {
                    return;
                }
                self.handle(event);
            }
            // Before the look and not after it: a long look can't age out what it found before the
            // system's report of it, which waits in the inbox, is sorted.
            self.forget(Instant::now());
            self.look();
            self.watch_again();
        }
    }

    fn handle(&mut self, event: Event) {
        match event {
            Event::Path { what: What::Created { folder }, ref path, .. } => {
                // What a look reported is reported once.
                if let Some(found) = self.found.get_mut(path) {
                    // The system says a folder only once it watches it, which can be after a look
                    // listed it, and what came between is the look's to find. Once more, then.
                    if folder && found.listed && !found.said {
                        found.said = true;
                        self.pending.insert(path.clone());
                    }
                    return;
                }
                let path = path.clone();
                self.sorter.sort(event);
                if !self.pending.is_empty() || folder {
                    self.found.insert(path.clone(), Found { at: Instant::now(), listed: false, said: true, folder });
                }
                if folder {
                    self.pending.insert(path);
                }
            }
            Event::Path { what: What::Removed, ref path, .. } => {
                take_below(&mut self.found, path);
                take_below_set(&mut self.pending, path);
                take_below_set(&mut self.unseen, path);
                self.sorter.sort(event);
            }
            Event::Path { what: What::MovedFrom, ref path, .. } => {
                self.leaving_from = Some(path.clone());
                self.leaving_found = take_below(&mut self.found, path);
                self.leaving = take_below_set(&mut self.pending, path);
                self.leaving.extend(take_below_set(&mut self.unseen, path));
                self.sorter.sort(event);
            }
            Event::Path { what: What::MovedTo, ref path, .. } => {
                let path = path.clone();
                // What was here before is not: a folder renamed or moved in takes its place.
                take_below(&mut self.found, &path);
                take_below_set(&mut self.pending, &path);
                take_below_set(&mut self.unseen, &path);
                // A folder moved in from outside: what it holds is news.
                let Some(from) = self.sorter.sort(event) else {
                    self.pending.insert(path);
                    return;
                };
                // What else was said of the old name, and on macOS of the new one, came between.
                if self.leaving_from.as_ref() != Some(&from) {
                    return;
                }
                self.leaving_from = None;
                let leaving = std::mem::take(&mut self.leaving);
                let leaving_found = std::mem::take(&mut self.leaving_found);
                // Renamed: the script knows what it holds, but for the new folders in it, which are
                // to be looked into still, under the new name.
                let moved = |old: &Path| old.strip_prefix(&from).ok().map(|rest| path.join(rest));
                for old in leaving {
                    self.pending.extend(moved(&old));
                }
                // What was reported under the old name was renamed with it. inotify watches a folder
                // renamed in its tree afresh, so new folders a look listed lately are listed again,
                // for what came before the system watched them.
                for (old, found) in leaving_found {
                    if let Some(new) = moved(&old) {
                        if found.folder && found.listed {
                            self.pending.insert(new.clone());
                        }
                        self.found.insert(new, found);
                    }
                }
            }
            Event::Overflow(_) | Event::Dropped => {
                self.found.clear();
                self.pending.clear();
                self.unseen.clear();
                self.leaving_from = None;
                self.leaving.clear();
                self.leaving_found.clear();
                // Only inotify watches folder by folder, and only the system's loss can have kept it
                // from watching new ones. The others watch the whole tree.
                match event {
                    Event::Overflow(reason) if cfg!(any(target_os = "linux", target_os = "android")) => {
                        self.rewatch.due = true;
                        self.rewatch.reason = reason.or(self.rewatch.reason.take());
                    }
                    event => {
                        self.sorter.sort(event);
                    }
                }
            }
            Event::Path { .. } | Event::Unpair | Event::Failed(_) | Event::Unreadable(..) | Event::Gone => {
                self.sorter.sort(event);
            }
        }
    }

    /// Watches the tree again, which inotify does by adding what it doesn't watch, once that is due,
    /// and then says the loss. Folders it can't watch are said once, as they were the first time.
    fn watch_again(&mut self) {
        let now = Instant::now();
        if !self.rewatch.due || now < self.rewatch.not_before {
            return;
        }
        self.rewatch.due = false;
        let watched = self.system.as_mut().map_or(Ok(()), |system| system.watch_with(&self.filter.folder, tree()));
        // As long again as the walk took, or a second, before another.
        self.rewatch.not_before = Instant::now() + REWATCH_EVERY.max(now.elapsed());
        let reason = self.rewatch.reason.take();
        self.sorter.sort(match watched {
            Ok(()) => Event::Overflow(reason),
            Err(error) => Event::Failed(error.to_string()),
        });
    }

    /// Forgets, about once a second, what was found long enough ago that the system has said it.
    fn forget(&mut self, now: Instant) {
        if self.found.is_empty() || now.duration_since(self.forgot) < FOUND_FOR / 2 {
            return;
        }
        self.forgot = now;
        self.found.retain(|_, found| now.duration_since(found.at) < FOUND_FOR);
    }

    /// Waits until the system watches every folder it has reported. inotify's thread answers
    /// between two batches of events, after it has watched the new folders of the last. The other
    /// systems watch the whole tree from the start.
    fn settle(&self) {
        if !cfg!(any(target_os = "linux", target_os = "android")) {
            return;
        }
        if let Some(system) = &self.system {
            // The answer itself is nothing new, and neither is a failure to give one.
            let _ = system.watched_paths();
        }
    }

    /// Reports what the pending folders hold already, and what new folders below them hold.
    fn look(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let pending = std::mem::take(&mut self.pending);
        let now = Instant::now();
        let mut folders: Vec<PathBuf> = Vec::new();
        for path in &pending {
            // A link to a folder is no new folder, and can lead back to this one.
            match std::fs::symlink_metadata(self.filter.on_disk(path)) {
                Ok(found) if found.is_dir() => {
                    // Listed, so listed again if it is renamed before the system watches it afresh.
                    self.found
                        .entry(path.clone())
                        .or_insert(Found { at: now, listed: true, said: true, folder: true })
                        .listed = true;
                    folders.push(path.clone());
                }
                Err(error) if error.kind() == ErrorKind::NotFound => {
                    self.unseen.insert(path.clone());
                }
                _ => {}
            }
        }
        if folders.is_empty() {
            return;
        }
        self.settle();
        while let Some(folder) = folders.pop() {
            let entries = match std::fs::read_dir(self.filter.on_disk(&folder)) {
                Ok(entries) => entries,
                Err(error) => {
                    if error.kind() == ErrorKind::NotFound {
                        self.unseen.insert(folder);
                    }
                    continue;
                }
            };
            let mut changes = Vec::new();
            for entry in entries.flatten() {
                let Some(path) = self.filter.reported(inside(&folder, &entry.file_name())) else {
                    continue;
                };
                // A pending folder is listed on its own.
                if pending.contains(&path) {
                    continue;
                }
                let is_folder = entry.file_type().is_ok_and(|found| found.is_dir());
                match self.found.get_mut(&path) {
                    // Listed already: what it holds came after, and it is listed again if the system
                    // only watched it later.
                    Some(Found { listed: true, .. }) => continue,
                    // Reported by the system, which says nothing of what it held already.
                    Some(found) => found.listed = true,
                    None => {
                        self.found
                            .insert(path.clone(), Found { at: now, listed: true, said: false, folder: is_folder });
                        changes.push(Change::new(Kind::Created, path.clone()));
                    }
                }
                if is_folder {
                    folders.push(path);
                }
            }
            // One folder's at once. Past a loss the script looks for itself.
            if !self.sorter.shared.fill(|queue| queue.push_all(changes)) {
                return;
            }
        }
    }
}

/// How a whole tree is watched.
pub(super) fn tree() -> WatchPathConfig {
    WatchPathConfig::new(RecursiveMode::Recursive).with_dereference_symlinks(true)
}

#[cfg(test)]
mod tests {
    use super::super::queue::Queue;
    use super::super::queue::tests::{lines, reasons};
    use super::*;

    fn filter(folder: &Path) -> Filter {
        Filter {
            folder: folder.to_path_buf(),
            base: folder.to_path_buf(),
            file: None,
            exclude: vec!["target".into(), ".git".into()],
            polls: false,
            ignores_case: false,
        }
    }

    struct Tree {
        root: PathBuf,
        worker: Worker,
        shared: Arc<Shared>,
    }

    impl Tree {
        fn new(name: &str) -> Tree {
            let root = std::env::temp_dir().join(format!("l3i-watch-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&root);
            std::fs::create_dir_all(&root).unwrap();
            let shared = Arc::new(Shared::new(Queue::new(64, root.clone())));
            let sorter = Sorter::new(Arc::clone(&shared));
            let worker = Worker::new(Arc::new(Inbox::new(64)), Arc::new(filter(&root)), sorter, None);
            Tree { root, worker, shared }
        }

        fn write(&self, path: &str) {
            let path = self.root.join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, "x").unwrap();
        }

        /// Sorts one batch of the system's events, as the worker does, and looks.
        fn batch(&mut self, events: &[(What, &str)]) {
            for &(what, path) in events {
                let path = self.root.join(path);
                self.worker.handle(Event::Path { what, path, rename: None });
            }
            self.worker.look();
        }

        /// What is queued, below the root and in any order, since a folder lists in any.
        fn queued(&self) -> Vec<String> {
            let root = format!("{}{}", self.root.display(), std::path::MAIN_SEPARATOR);
            let mut lines: Vec<String> =
                lines(&self.shared).iter().map(|line| line.replace(&root, "").replace('\\', "/")).collect();
            lines.sort();
            lines
        }
    }

    impl Drop for Tree {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    const FOLDER: What = What::Created { folder: true };

    /// `lines`, less `created tmp` on macOS: there a folder made and renamed straight away is one
    /// FSEvents record, made and renamed, and the rename is the news.
    fn but_on_macos(lines: &[&str]) -> Vec<String> {
        lines
            .iter()
            .filter(|line| !(cfg!(target_os = "macos") && **line == "created tmp"))
            .map(|line| (*line).to_owned())
            .collect()
    }
    const FILE: What = What::Created { folder: false };

    /// An installer's way: fill a folder under another name, then give it its own. The script's side
    /// hears of the first name only once the second is there.
    #[test]
    fn a_folder_filled_and_renamed_before_anyone_looked_is_seen_whole() {
        let mut tree = Tree::new("unpack");
        tree.write("final/deep/file");
        tree.batch(&[(FOLDER, "tmp"), (What::MovedFrom, "tmp"), (What::MovedTo, "final")]);
        assert_eq!(
            tree.queued(),
            but_on_macos(&["created final/deep", "created final/deep/file", "created tmp", "renamed final"])
        );
    }

    /// The same, when the look came first and found the folder gone.
    #[test]
    fn a_folder_gone_before_its_look_is_looked_into_under_its_new_name() {
        let mut tree = Tree::new("unseen");
        tree.batch(&[(FOLDER, "tmp"), (FOLDER, "tmp/deep")]);
        tree.write("final/deep/file");
        tree.batch(&[(What::MovedFrom, "tmp"), (What::MovedTo, "final")]);
        assert_eq!(
            tree.queued(),
            ["created final/deep/file", "created tmp", "created tmp/deep", "renamed final"],
            "final/deep was reported as tmp/deep, which the rename renames"
        );
    }

    #[test]
    fn a_folder_renamed_in_the_tree_is_not_news() {
        let mut tree = Tree::new("renamed");
        tree.write("new/old/file");
        tree.batch(&[(What::MovedFrom, "old"), (What::MovedTo, "new")]);
        assert_eq!(tree.queued(), ["renamed new"]);
    }

    /// inotify watches a renamed folder afresh: what a look listed under the old name is listed
    /// again, for what was made before the system watched it.
    #[test]
    fn a_new_folder_renamed_is_listed_again_under_its_new_name() {
        let mut tree = Tree::new("relisted");
        std::fs::create_dir_all(tree.root.join("final/deep")).unwrap();
        tree.batch(&[(FOLDER, "tmp")]);
        tree.worker
            .found
            .insert(tree.root.join("tmp/deep"), Found { at: Instant::now(), listed: true, said: false, folder: true });
        tree.write("final/deep/file");
        tree.batch(&[(What::MovedFrom, "tmp"), (What::MovedTo, "final")]);
        assert_eq!(tree.queued(), but_on_macos(&["created final/deep/file", "created tmp", "renamed final"]));
    }

    #[test]
    fn renames_one_after_another_are_followed_to_the_last_name() {
        let mut tree = Tree::new("chain");
        tree.write("final/file");
        tree.batch(&[
            (FOLDER, "tmp"),
            (What::MovedFrom, "tmp"),
            (What::MovedTo, "mid"),
            (What::MovedFrom, "mid"),
            (What::MovedTo, "final"),
        ]);
        assert_eq!(tree.queued(), but_on_macos(&["created final/file", "created tmp", "renamed final", "renamed mid"]));
    }

    #[test]
    fn what_a_look_found_is_reported_once_and_not_looked_into_again() {
        let mut tree = Tree::new("once");
        tree.write("new/sub/file");
        tree.batch(&[(FOLDER, "new")]);
        // The system catches up with what the look found.
        tree.batch(&[(FOLDER, "new/sub"), (FILE, "new/sub/file")]);
        assert_eq!(tree.queued(), ["created new", "created new/sub", "created new/sub/file"]);
        assert!(tree.worker.pending.is_empty());
        // The whole folder goes, and another of its name comes.
        tree.batch(&[(What::MovedFrom, "new"), (FOLDER, "new")]);
        assert_eq!(tree.queued().iter().filter(|line| *line == "created new/sub/file").count(), 2);
    }

    /// A look can list a folder before the system watches it. What is made between is the look's.
    #[test]
    fn a_folder_listed_before_the_system_watched_it_is_listed_again_when_it_does() {
        let mut tree = Tree::new("between");
        std::fs::create_dir_all(tree.root.join("new/sub")).unwrap();
        tree.batch(&[(FOLDER, "new")]);
        tree.write("new/sub/file");
        tree.batch(&[(FOLDER, "new/sub")]);
        assert_eq!(tree.queued(), ["created new", "created new/sub", "created new/sub/file"]);
        // Said again, it is nothing new.
        tree.batch(&[(FOLDER, "new/sub")]);
        assert!(tree.worker.pending.is_empty());
        assert_eq!(tree.queued().len(), 3);
    }

    #[test]
    fn what_the_system_said_before_the_look_is_not_said_again() {
        let mut tree = Tree::new("before");
        tree.write("new/early");
        tree.batch(&[(FOLDER, "new"), (FILE, "new/early")]);
        assert_eq!(tree.queued(), ["created new", "created new/early"]);
    }

    #[test]
    fn a_tree_is_listed_once_whatever_the_system_says_of_its_folders() {
        let mut tree = Tree::new("depth");
        tree.write("a/b/c/d/file");
        tree.batch(&[(FOLDER, "a"), (FOLDER, "a/b"), (FOLDER, "a/b/c")]);
        assert_eq!(
            tree.queued(),
            ["created a", "created a/b", "created a/b/c", "created a/b/c/d", "created a/b/c/d/file"]
        );
    }

    #[test]
    fn a_look_leaves_out_what_is_excluded() {
        let mut tree = Tree::new("excluded");
        tree.write("new/target/out");
        tree.write("new/main");
        tree.batch(&[(FOLDER, "new")]);
        assert_eq!(tree.queued(), ["created new", "created new/main"]);
    }

    #[test]
    fn what_was_found_is_forgotten_after_a_while() {
        let mut tree = Tree::new("forgotten");
        tree.write("new/file");
        tree.batch(&[(FOLDER, "new")]);
        let then = Instant::now();
        tree.worker.forget(then);
        assert!(!tree.worker.found.is_empty());
        tree.worker.forget(then + FOUND_FOR);
        assert!(tree.worker.found.is_empty());
    }

    #[test]
    fn nothing_is_said_after_the_folder_is_gone() {
        let mut tree = Tree::new("gone");
        tree.worker.handle(Event::Gone);
        tree.batch(&[(What::Changed, "file")]);
        assert_eq!(lines(&tree.shared), [format!("removed {}", tree.root.display())]);
    }

    /// inotify says this of each folder it can't watch at every walk, and polling at every look:
    /// neither may start another walk or lose what is queued.
    #[test]
    fn an_unreadable_folder_is_one_loss_and_takes_nothing_with_it() {
        let mut tree = Tree::new("unreadable");
        tree.batch(&[(What::Changed, "file")]);
        for _ in 0..3 {
            tree.worker.handle(Event::Unreadable(Some(tree.root.join("locked")), "denied".to_owned()));
        }
        assert!(!tree.worker.rewatch.due);
        let root = tree.root.display();
        assert_eq!(tree.queued(), ["changed file".to_owned(), format!("lost {root}").replace('\\', "/")]);
    }

    #[test]
    fn only_the_systems_loss_watches_the_tree_again() {
        let mut tree = Tree::new("overflow");
        tree.worker.handle(Event::Dropped);
        assert!(!tree.worker.rewatch.due);
        tree.worker.handle(Event::Overflow(None));
        assert_eq!(tree.worker.rewatch.due, cfg!(any(target_os = "linux", target_os = "android")));
    }

    /// What comes after a loss is all watched: inotify's loss is said once the tree is watched again.
    #[test]
    fn the_systems_loss_is_said_once_the_tree_is_watched_again() {
        let mut tree = Tree::new("rewatch");
        tree.worker.handle(Event::Overflow(Some("queue overflow".to_owned())));
        let lost = vec![format!("lost {}", tree.root.display())];
        if cfg!(any(target_os = "linux", target_os = "android")) {
            assert_eq!(lines(&tree.shared), Vec::<String>::new());
            tree.worker.handle(Event::Overflow(None));
            tree.worker.watch_again();
            assert!(!tree.worker.rewatch.due);
        }
        assert_eq!(lines(&tree.shared), lost);
        assert_eq!(reasons(&tree.shared), [Some("queue overflow".to_owned())]);
    }

    /// FSEvents says everything lately done to the old name after its rename, and the new name's
    /// creation before it: the rename is followed through all of that.
    #[test]
    fn a_rename_is_followed_whatever_is_said_of_its_names_between() {
        let mut tree = Tree::new("between-names");
        tree.batch(&[(FOLDER, "tmp"), (FOLDER, "tmp/deep")]);
        tree.write("final/deep/file");
        let mut events = vec![(What::MovedFrom, "tmp"), (What::Changed, "tmp"), (What::Removed, "tmp")];
        if cfg!(target_os = "macos") {
            events.push((FOLDER, "final"));
        }
        events.push((What::MovedTo, "final"));
        tree.batch(&events);
        assert_eq!(tree.queued(), ["created final/deep/file", "created tmp", "created tmp/deep", "renamed final"]);
    }

    /// The new folder itself was listed, and inotify watches it afresh under its new name.
    #[test]
    fn a_new_folder_renamed_is_listed_again_itself() {
        let mut tree = Tree::new("relisted-itself");
        std::fs::create_dir(tree.root.join("tmp")).unwrap();
        tree.batch(&[(FOLDER, "tmp")]);
        std::fs::rename(tree.root.join("tmp"), tree.root.join("final")).unwrap();
        tree.write("final/file");
        tree.batch(&[(What::MovedFrom, "tmp"), (What::MovedTo, "final")]);
        assert_eq!(tree.queued(), but_on_macos(&["created final/file", "created tmp", "renamed final"]));
    }

    #[test]
    fn a_folder_unreadable_again_after_it_was_removed_is_said_again() {
        let mut tree = Tree::new("unreadable-again");
        let locked = tree.root.join("locked");
        let unreadable = || Event::Unreadable(Some(locked.clone()), "denied".to_owned());
        tree.worker.handle(unreadable());
        tree.worker.handle(unreadable());
        tree.worker.handle(Event::Path { what: What::Removed, path: locked.clone(), rename: None });
        tree.worker.handle(unreadable());
        assert_eq!(tree.queued().iter().filter(|line| line.starts_with("lost")).count(), 2);
    }

    #[test]
    fn a_full_inbox_is_a_loss() {
        let inbox = Inbox::new(2);
        for name in ["a", "b", "c"] {
            inbox.push(Event::Path { what: What::Removed, path: name.into(), rename: None });
        }
        let events = inbox.take(None).unwrap();
        assert_eq!(events.len(), 2);
        assert_eq!(events[0], Event::Dropped);
        assert_eq!(inbox.take(Some(Instant::now())).unwrap().len(), 0);
        inbox.close();
        assert!(inbox.take(None).is_none());
    }

    #[test]
    fn a_filter_leaves_out_names_at_any_depth_and_never_the_folders_above() {
        let filter = filter(Path::new("target/app"));
        assert!(filter.reported("target/app/src/main".into()).is_some());
        assert!(filter.reported("target/app/targets".into()).is_some());
        assert!(filter.reported("target/app/deep/target/debug/x".into()).is_none());
        assert!(filter.reported("target/app/.git".into()).is_none());
    }

    #[test]
    fn case_counts_where_the_folder_says_it_does() {
        let mut filter = filter(Path::new("app"));
        assert!(filter.reported("app/Target/x".into()).is_some());
        filter.ignores_case = true;
        assert!(filter.reported("app/Target/x".into()).is_none());
        // This system's folders count case, so it is never asked to ignore it.
        if !cfg!(any(windows, target_os = "macos")) {
            assert!(!ignores_case(&std::env::temp_dir()));
        }
    }

    #[test]
    fn a_file_is_reported_as_it_was_named_and_its_neighbours_are_not() {
        let file = Some(("settings.toml".into(), PathBuf::from("settings.toml")));
        let filter = Filter { file, exclude: Vec::new(), ..filter(Path::new(".")) };
        assert_eq!(filter.reported("./settings.toml".into()), Some("settings.toml".into()));
        assert_eq!(filter.reported("./settings.toml~".into()), None);
        assert_eq!(filter.reported("./sub/settings.toml".into()), None);
        // A neighbour's half of a rename parts the file's own from the next, and the folder's end is
        // the file's.
        let renamed =
            |mode, path: &str| Ok(notify::Event::new(EventKind::Modify(ModifyKind::Name(mode))).add_path(path.into()));
        assert_eq!(filter.read(renamed(RenameMode::To, "./settings.toml~")), Some(Event::Unpair));
        assert_eq!(filter.read(renamed(RenameMode::From, ".")), Some(Event::Gone));
    }

    /// How FSEvents names a rename: each side alike.
    #[test]
    fn the_side_of_a_rename_is_told_by_what_is_there() {
        let tree = Tree::new("sides");
        tree.write("new");
        let filter = filter(&tree.root);
        let renamed = |path: &str| {
            let event = notify::Event::new(EventKind::Modify(ModifyKind::Name(RenameMode::Any)));
            filter.read(Ok(event.add_path(tree.root.join(path))))
        };
        let what = |event: Option<Event>| match event {
            Some(Event::Path { what, .. }) => what,
            other => panic!("{other:?}"),
        };
        assert_eq!(what(renamed("old")), What::MovedFrom);
        assert_eq!(what(renamed("new")), What::MovedTo);
    }

    #[test]
    fn an_error_of_one_folder_is_unreadable_and_of_none_a_failure() {
        let filter = filter(Path::new("app"));
        let error = |paths: &[&str]| {
            let mut error = notify::Error::generic("denied");
            for path in paths {
                error = error.add_path(PathBuf::from(path));
            }
            filter.read(Err(error))
        };
        assert!(matches!(error(&["app/locked"]), Some(Event::Unreadable(Some(_), _))));
        // Gone before the system looked at it: its removal says all there is.
        let gone = notify::Error::path_not_found().add_path("app/brief".into());
        assert_eq!(filter.read(Err(gone)), None);
        let gone = notify::Error::io(std::io::ErrorKind::NotFound.into()).add_path("app/brief".into());
        assert_eq!(filter.read(Err(gone)), None);
        assert_eq!(error(&["app/target/locked"]), None);
        assert!(matches!(error(&[]), Some(Event::Failed(_))));
    }

    #[test]
    fn a_folder_is_reported_with_its_own_separators() {
        if cfg!(windows) {
            assert_eq!(as_reported(r"\\?\C:/x/y".into()), PathBuf::from(r"\\?\C:\x\y"));
            assert_eq!(as_reported("C:/x/y".into()), PathBuf::from("C:/x/y"));
            assert_eq!(as_reported(r"C:\x/y".into()), PathBuf::from(r"C:\x\y"));
        } else {
            assert_eq!(as_reported(r"a\b/c".into()), PathBuf::from(r"a\b/c"));
        }
    }
}
