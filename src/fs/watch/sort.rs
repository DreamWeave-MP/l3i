//! From the system's events to changes.
//!
//! [`Filter`] reads an event on the system's thread, with no lock held, and drops what nobody asked
//! about. [`Sorter`] queues what is left. That is all of it for one file or one folder.
//!
//! Below a folder it takes more: nothing is said of what a new folder holds already. inotify watches
//! one folder at a time, so a new one can be filled first, and on every system a folder moved in
//! whole is one event. So a [`Worker`] on a thread of its own looks into each new folder before it
//! goes on to the next event. It can wait there for as long as the system takes, and the script never
//! does.

use std::collections::{BTreeSet, HashSet, VecDeque};
use std::ffi::{OsStr, OsString};
use std::io::ErrorKind;
use std::ops::Bound;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

use notify::event::{CreateKind, EventKind, ModifyKind, RenameMode};
use notify::{RecursiveMode, WatchPathConfig};

use super::queue::{Change, Kind, Shared};

pub(super) type System = Box<dyn notify::Watcher + Send>;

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
    /// Changes were lost, and why if the system said.
    Lost(Option<String>),
    /// A part of the tree can't be looked at, which polling says again at every look.
    Unreadable(String),
    /// The watched folder was removed or has another name.
    Gone,
    /// Everything the look of this number saw has been reported by now.
    Looked(u64),
}

/// What of the system's events the script asked for.
#[derive(Debug)]
pub(super) struct Filter {
    /// The folder the system watches.
    pub(super) folder: PathBuf,
    /// The one file wanted in it, and the path to report it by.
    pub(super) file: Option<(OsString, PathBuf)>,
    /// Names whose files and folders, at any depth, are left out.
    pub(super) exclude: Vec<OsString>,
    pub(super) polls: bool,
}

/// Whether two names are one file's, where the system keeps the case it was given but ignores it.
fn same_name(a: &OsStr, b: &OsStr) -> bool {
    if a == b || !cfg!(any(windows, target_os = "macos")) {
        return a == b;
    }
    if a.is_ascii() && b.is_ascii() {
        return a.eq_ignore_ascii_case(b);
    }
    a.to_string_lossy().to_lowercase() == b.to_string_lossy().to_lowercase()
}

fn exists(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok()
}

/// The path of `name` in `folder`, with the separators the system's events have on Windows: those
/// the script used.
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

impl Filter {
    /// The path to report `path` by, or `None` for one nobody asked about.
    fn reported(&self, path: PathBuf) -> Option<PathBuf> {
        if let Some((name, reported)) = &self.file {
            let is_file = path.parent() == Some(self.folder.as_path())
                && path.file_name().is_some_and(|found| same_name(found, name));
            return is_file.then(|| reported.clone());
        }
        let below = path.strip_prefix(&self.folder).unwrap_or(&path);
        let excluded = below.components().any(|part| match part {
            Component::Normal(part) => self.exclude.iter().any(|name| same_name(part, name)),
            _ => false,
        });
        (!excluded).then_some(path)
    }

    /// What an event of the system's says, if anyone asked.
    pub(super) fn read(&self, event: notify::Result<notify::Event>) -> Option<Event> {
        let event = match event {
            Ok(event) => event,
            Err(error) if self.polls => {
                let message = error.to_string();
                if let Some(path) = error.paths.into_iter().next() {
                    self.reported(path)?;
                }
                return Some(Event::Unreadable(message));
            }
            Err(error) => return Some(Event::Lost(Some(error.to_string()))),
        };
        if event.need_rescan() {
            return Some(Event::Lost(None));
        }
        let rename = event.tracker();
        let path = event.paths.into_iter().next()?;
        let what = match event.kind {
            // Both halves were reported before they are reported together.
            EventKind::Modify(ModifyKind::Name(RenameMode::Both)) => return None,
            EventKind::Create(kind) => What::Created { folder: kind != CreateKind::File },
            // FSEvents can report a file removed and made again as one event, which is read as
            // made and then removed.
            EventKind::Remove(_) if cfg!(target_os = "macos") && exists(&path) => What::Changed,
            EventKind::Remove(_) => What::Removed,
            EventKind::Modify(ModifyKind::Name(RenameMode::From)) => What::MovedFrom,
            EventKind::Modify(ModifyKind::Name(RenameMode::To)) => What::MovedTo,
            // A name came or went, and the system doesn't say which.
            EventKind::Modify(ModifyKind::Name(_)) if exists(&path) => What::Created { folder: true },
            EventKind::Modify(ModifyKind::Name(_)) => What::Removed,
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
    shared: Arc<Shared>,
    /// What was already said to be unreadable.
    unreadable: HashSet<String>,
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
            Event::Path { what, path, rename } => self.shared.fill(|queue| {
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
            }),
            Event::Unpair => {
                self.shared.fill(super::queue::Queue::unpair);
                None
            }
            Event::Lost(message) => {
                self.shared.fill(|queue| queue.lose(message));
                None
            }
            Event::Unreadable(message) => {
                if self.unreadable.insert(message.clone()) {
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
            Event::Looked(_) => None,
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
        let mut dead = VecDeque::new();
        if state.events.len() >= self.limit && !matches!(event, Event::Looked(_)) {
            dead = std::mem::take(&mut state.events);
            state.events.push_back(Event::Lost(None));
        }
        state.events.push_back(event);
        drop(state);
        drop(dead);
        self.filled.notify_one();
    }

    /// Waits for events and takes them all, or `None` once closed.
    fn take(&self) -> Option<VecDeque<Event>> {
        let mut state = self.state();
        while state.events.is_empty() && !state.closed {
            state = self.filled.wait(state).unwrap_or_else(PoisonError::into_inner);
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

/// Sorts the events of a whole tree.
pub(super) struct Worker {
    pub(super) inbox: Arc<Inbox>,
    pub(super) filter: Arc<Filter>,
    pub(super) sorter: Sorter,
    /// The system's watch, which ends with the worker.
    pub(super) system: Option<System>,
    /// What a look found and the system may still report.
    found: BTreeSet<PathBuf>,
    /// New folders that had gone before a look: under another name, they still need one.
    unseen: BTreeSet<PathBuf>,
    /// Those of `unseen` in what is being renamed.
    leaving: Vec<PathBuf>,
    looks: u64,
}

/// The paths in `paths` that are `folder` or below it, taken out.
fn take_below(paths: &mut BTreeSet<PathBuf>, folder: &Path) -> Vec<PathBuf> {
    // Paths order by their parts, so a folder and all below it are side by side.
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
        Worker {
            inbox,
            filter,
            sorter,
            system,
            found: BTreeSet::new(),
            unseen: BTreeSet::new(),
            leaving: Vec::new(),
            looks: 0,
        }
    }

    pub(super) fn run(mut self) {
        while let Some(events) = self.inbox.take() {
            for event in events {
                if self.sorter.gone || self.inbox.is_closed() {
                    return;
                }
                self.handle(event);
            }
        }
    }

    fn handle(&mut self, event: Event) {
        match event {
            Event::Path { what: What::Created { folder }, ref path, .. } => {
                let path = path.clone();
                if !self.found.contains(&path) {
                    self.sorter.sort(event);
                }
                // One that was found is looked into too: files can have come between that look and
                // the system's watch.
                if folder {
                    self.look(&path);
                }
            }
            Event::Path { what: What::Removed, ref path, .. } => {
                take_below(&mut self.found, path);
                take_below(&mut self.unseen, path);
                self.sorter.sort(event);
            }
            Event::Path { what: What::MovedFrom, ref path, .. } => {
                take_below(&mut self.found, path);
                self.leaving = take_below(&mut self.unseen, path);
                self.sorter.sort(event);
            }
            Event::Path { what: What::MovedTo, ref path, .. } => {
                let path = path.clone();
                let leaving = std::mem::take(&mut self.leaving);
                let Some(from) = self.sorter.sort(event) else {
                    self.look(&path);
                    return;
                };
                for old in leaving {
                    match old.strip_prefix(&from) {
                        Ok(rest) if !rest.as_os_str().is_empty() => self.look(&path.join(rest)),
                        _ => self.look(&path),
                    }
                }
            }
            Event::Lost(message) => {
                self.found.clear();
                self.unseen.clear();
                let message = self.watch_again().or(message);
                self.sorter.sort(Event::Lost(message));
            }
            Event::Looked(look) => {
                if look == self.looks {
                    self.found.clear();
                }
            }
            Event::Path { .. } | Event::Unpair | Event::Unreadable(_) | Event::Gone => {
                self.sorter.sort(event);
            }
        }
    }

    /// Watches the folders whose creation inotify lost, which nothing else would. The other systems
    /// watch a tree whole. The answer is what went wrong.
    fn watch_again(&mut self) -> Option<String> {
        if !cfg!(any(target_os = "linux", target_os = "android")) {
            return None;
        }
        let system = self.system.as_mut()?;
        system.watch_with(&self.filter.folder, tree()).err().map(|error| error.to_string())
    }

    /// Waits until the system watches every folder it has reported. inotify's thread answers
    /// between two batches of events, after it has watched the new folders of the last.
    fn settle(&self) {
        if let Some(system) = &self.system {
            // The answer itself is nothing new, and neither is a failure to give one.
            let _ = system.watched_paths();
        }
    }

    /// Reports what `folder` holds already, if it is one.
    fn look(&mut self, folder: &Path) {
        // A link to a folder is no new folder, and can lead back to this one.
        match std::fs::symlink_metadata(folder) {
            Ok(found) if found.is_dir() => {}
            Err(error) if error.kind() == ErrorKind::NotFound => {
                self.unseen.insert(folder.to_path_buf());
                return;
            }
            _ => return,
        }
        self.settle();
        let mut folders = vec![folder.to_path_buf()];
        while let Some(folder) = folders.pop() {
            let entries = match std::fs::read_dir(&folder) {
                Ok(entries) => entries,
                Err(error) => {
                    if error.kind() == ErrorKind::NotFound {
                        self.unseen.insert(folder);
                    }
                    continue;
                }
            };
            for entry in entries.flatten() {
                let Some(path) = self.filter.reported(inside(&folder, &entry.file_name())) else {
                    continue;
                };
                if !self.found.insert(path.clone()) {
                    continue;
                }
                let is_folder = entry.file_type().is_ok_and(|found| found.is_dir());
                // Past a loss the script looks for itself.
                if !self.sorter.shared.fill(|queue| queue.push(Change::new(Kind::Created, path.clone()))) {
                    return;
                }
                if is_folder {
                    folders.push(path);
                }
            }
        }
        // All that was seen here is in the inbox after this, so it can be forgotten from there on.
        self.settle();
        self.looks += 1;
        self.inbox.push(Event::Looked(self.looks));
    }
}

/// How a whole tree is watched.
pub(super) fn tree() -> WatchPathConfig {
    WatchPathConfig::new(RecursiveMode::Recursive).with_dereference_symlinks(true)
}

#[cfg(test)]
mod tests {
    use super::super::queue::Queue;
    use super::super::queue::tests::lines;
    use super::*;

    fn filter(folder: &Path) -> Filter {
        Filter { folder: folder.to_path_buf(), file: None, exclude: vec!["target".into(), ".git".into()], polls: false }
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

        fn say(&mut self, what: What, path: &str) {
            let path = self.root.join(path);
            self.worker.handle(Event::Path { what, path, rename: None });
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

    /// An installer's way: fill a folder under another name, then give it its own. The script's side
    /// hears of the first name only once the second is there.
    #[test]
    fn a_folder_filled_and_renamed_before_anyone_looked_is_seen_whole() {
        let mut tree = Tree::new("unpack");
        tree.write("final/deep/file");
        tree.say(FOLDER, "tmp");
        tree.say(What::MovedFrom, "tmp");
        tree.say(What::MovedTo, "final");
        assert_eq!(tree.queued(), ["created final/deep", "created final/deep/file", "created tmp", "renamed final"]);
    }

    #[test]
    fn what_a_look_found_is_reported_once_until_it_is_removed() {
        let mut tree = Tree::new("once");
        tree.write("new/sub/file");
        tree.say(FOLDER, "new");
        tree.say(FOLDER, "new/sub");
        tree.say(What::Created { folder: false }, "new/sub/file");
        assert_eq!(tree.queued(), ["created new", "created new/sub", "created new/sub/file"]);
        // The whole folder goes, and another of its name comes.
        tree.say(What::MovedFrom, "new");
        tree.say(FOLDER, "new");
        assert_eq!(tree.queued().iter().filter(|line| *line == "created new/sub/file").count(), 2);
    }

    #[test]
    fn a_file_that_came_after_the_first_look_is_found_by_the_folders_own() {
        let mut tree = Tree::new("between");
        tree.write("new/sub/early");
        tree.say(FOLDER, "new");
        tree.write("new/sub/late");
        tree.say(FOLDER, "new/sub");
        assert_eq!(tree.queued(), ["created new", "created new/sub", "created new/sub/early", "created new/sub/late"]);
    }

    #[test]
    fn a_look_leaves_out_what_is_excluded() {
        let mut tree = Tree::new("excluded");
        tree.write("new/target/out");
        tree.write("new/main");
        tree.say(FOLDER, "new");
        assert_eq!(tree.queued(), ["created new", "created new/main"]);
    }

    #[test]
    fn what_was_found_is_forgotten_once_the_system_has_caught_up() {
        let mut tree = Tree::new("forgotten");
        tree.write("new/file");
        tree.say(FOLDER, "new");
        assert!(!tree.worker.found.is_empty());
        for event in tree.worker.inbox.take().unwrap() {
            tree.worker.handle(event);
        }
        assert!(tree.worker.found.is_empty());
    }

    #[test]
    fn nothing_is_said_after_the_folder_is_gone() {
        let mut tree = Tree::new("gone");
        tree.worker.handle(Event::Gone);
        tree.say(What::Changed, "file");
        assert_eq!(lines(&tree.shared), [format!("removed {}", tree.root.display())]);
    }

    #[test]
    fn an_unreadable_folder_is_one_loss_and_takes_nothing_with_it() {
        let mut tree = Tree::new("unreadable");
        tree.say(What::Changed, "file");
        for _ in 0..3 {
            tree.worker.handle(Event::Unreadable("denied".to_owned()));
        }
        let root = tree.root.display();
        assert_eq!(tree.queued(), ["changed file".to_owned(), format!("lost {root}").replace('\\', "/")]);
    }

    #[test]
    fn a_full_inbox_is_a_loss() {
        let inbox = Inbox::new(2);
        for name in ["a", "b", "c"] {
            inbox.push(Event::Path { what: What::Removed, path: name.into(), rename: None });
        }
        let events = inbox.take().unwrap();
        assert_eq!(events.len(), 2);
        assert_eq!(events[0], Event::Lost(None));
        inbox.close();
        assert!(inbox.take().is_none());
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
    fn a_file_is_reported_as_it_was_named_and_its_neighbours_are_not() {
        let file = Some(("settings.toml".into(), PathBuf::from("settings.toml")));
        let filter = Filter { folder: ".".into(), file, exclude: Vec::new(), polls: false };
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
}
