//! The changes a script hasn't taken yet, and waiting for one.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// How long the old name of a rename waits for the new one. The system queues them together.
/// Whether the system says a file was made at each write a while after it was: FSEvents does.
/// There a write is a change whatever is said with it, or the file's creation would be said again
/// instead.
const CREATION_LINGERS: bool = cfg!(target_os = "macos");
#[cfg(not(test))]
const HALF: Duration = Duration::from_millis(10);
/// Long enough that a test never outlasts it on a slow machine; those of its end set it past.
#[cfg(test)]
const HALF: Duration = Duration::from_secs(60);

/// What happened to a path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Created,
    Changed,
    Removed,
    Renamed,
    Lost,
}

impl Kind {
    pub(super) fn name(self) -> &'static str {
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
pub(super) struct Change {
    pub(super) kind: Kind,
    pub(super) path: PathBuf,
    /// The old path of a rename.
    pub(super) from: Option<PathBuf>,
    /// Why changes were lost, when the system said.
    pub(super) message: Option<String>,
    /// For the old name of a rename: when to stop expecting the new one.
    half: Option<Instant>,
    /// The number the system gave the rename, where it numbers them.
    rename: Option<usize>,
}

impl Change {
    pub(super) fn new(kind: Kind, path: PathBuf) -> Change {
        Change { kind, path, from: None, message: None, half: None, rename: None }
    }

    pub(super) fn lost(root: PathBuf, message: Option<String>) -> Change {
        Change { message, ..Change::new(Kind::Lost, root) }
    }
}

#[derive(Debug)]
pub(super) struct Queue {
    changes: VecDeque<Change>,
    limit: usize,
    root: PathBuf,
    /// Changes given up, to be freed once the lock is.
    dead: VecDeque<Change>,
    /// Why changes were last lost, while that loss is queued.
    reason: Option<String>,
    closed: bool,
}

/// Whether `change` is half of a rename that can still be joined: by the number inotify gives both
/// halves, or else for the moment the halves of one rename are said in.
fn waiting(change: &Change, rename: Option<usize>) -> bool {
    change.half.is_some_and(|until| rename.is_some() || Instant::now() < until)
}

impl Queue {
    pub(super) fn new(limit: usize, root: PathBuf) -> Queue {
        Queue { changes: VecDeque::new(), limit, root, dead: VecDeque::new(), reason: None, closed: false }
    }

    pub(super) fn root(&self) -> &Path {
        &self.root
    }

    /// Adds `change`, or loses everything when there is no room for it; false then, and once
    /// closed. The same file written again before anyone looked is still one change, and so is a
    /// creation the system said twice.
    pub(super) fn push(&mut self, change: Change) -> bool {
        if self.closed {
            return false;
        }
        if let Some(last) = self.changes.back_mut()
            && last.path == change.path
            && ((last.kind == change.kind && matches!(change.kind, Kind::Created | Kind::Changed | Kind::Removed))
                || (last.kind == Kind::Created && change.kind == Kind::Changed && !CREATION_LINGERS))
        {
            // An old name said after its removal waits for the new one all the same.
            if change.half.is_some() {
                last.half = change.half;
                last.rename = change.rename;
            }
            return true;
        }
        if self.changes.len() >= self.limit {
            self.lose(change.message);
            return false;
        }
        if change.message.is_some() {
            self.reason.clone_from(&change.message);
        }
        self.changes.push_back(change);
        true
    }

    /// Adds every change, as `push` does, until one is lost.
    pub(super) fn push_all(&mut self, changes: Vec<Change>) -> bool {
        changes.into_iter().all(|change| self.push(change))
    }

    /// Forgets what is queued: whoever hears of a loss has to look at everything again.
    pub(super) fn lose(&mut self, message: Option<String>) {
        if self.closed {
            return;
        }
        // A reason the system gave is not forgotten with the changes it explains.
        let message = message.or_else(|| self.reason.take());
        self.reason.clone_from(&message);
        self.dead = std::mem::take(&mut self.changes);
        let root = self.root.clone();
        self.changes.push_back(Change::lost(root, message));
    }

    /// The old name of a rename, which may be all of it: the new one can be outside the folder.
    pub(super) fn moved_from(&mut self, path: PathBuf, rename: Option<usize>) {
        self.push(Change { half: Some(Instant::now() + HALF), rename, ..Change::new(Kind::Removed, path) });
    }

    /// A creation that may yet turn out to be part of a rename, as FSEvents says: each name of a
    /// rename comes with every other thing lately done to it, the creation first. Held as an old
    /// name is, for a moment, unless something follows.
    pub(super) fn created_for_now(&mut self, path: PathBuf) {
        self.push(Change { half: Some(Instant::now() + HALF), ..Change::new(Kind::Created, path) });
    }

    /// Takes back the creation of `path` held last: it was one side of a rename.
    pub(super) fn take_back(&mut self, path: &Path) {
        if self
            .changes
            .back()
            .is_some_and(|last| last.kind == Kind::Created && last.path == path && waiting(last, None))
        {
            self.changes.pop_back();
        }
    }

    /// Whether `path` is the old name of a rename that is still waiting for the new one.
    pub(super) fn is_leaving(&self, path: &Path) -> bool {
        self.changes.back().is_some_and(|last| last.kind == Kind::Removed && last.path == path && waiting(last, None))
    }

    /// The new name of a rename: one change with the old name when that is the last thing queued,
    /// and then the old name is the answer.
    pub(super) fn moved_to(&mut self, path: PathBuf, rename: Option<usize>) -> Option<PathBuf> {
        if let Some(last) = self.changes.back_mut()
            && last.kind == Kind::Removed
            && last.rename == rename
            && waiting(last, rename)
        {
            let from = std::mem::take(&mut last.path);
            // A watched file whose name changed only its case is still the one file.
            if from == path {
                *last = Change::new(Kind::Changed, path);
                return Some(from);
            }
            *last = Change { from: Some(from.clone()), ..Change::new(Kind::Renamed, path) };
            return Some(from);
        }
        self.push(Change::new(Kind::Created, path));
        None
    }

    /// The other name of the rename was nobody's to hear of, so the old one stands alone.
    pub(super) fn unpair(&mut self) {
        if let Some(last) = self.changes.back_mut() {
            last.half = None;
        }
    }

    /// When the oldest change can be taken, if that isn't yet.
    fn ready_at(&self) -> Option<Instant> {
        if self.changes.len() == 1 { self.changes[0].half } else { None }
    }

    fn ready(&self, now: Instant) -> bool {
        !self.changes.is_empty() && self.ready_at().is_none_or(|at| at <= now)
    }

    fn pop(&mut self, now: Instant) -> Option<Change> {
        if !self.ready(now) {
            return None;
        }
        let change = self.changes.pop_front()?;
        // The script has heard why.
        if change.message.is_some() {
            self.reason = None;
        }
        Some(change)
    }
}

type Wake = Box<dyn Fn() + Send>;

/// What the threads that fill the queue and the script share.
pub(crate) struct Shared {
    queue: Mutex<Queue>,
    filled: Condvar,
    /// Wakes the poller watching this watcher.
    wake: Mutex<Option<Wake>>,
}

impl Shared {
    pub(super) fn new(queue: Queue) -> Shared {
        Shared { queue: Mutex::new(queue), filled: Condvar::new(), wake: Mutex::new(None) }
    }

    fn queue(&self) -> MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Does `work` on the queue, and wakes whoever waits if that gave them something to wait for.
    /// Nobody sleeps while a change is ready, so nothing is owed when one already was.
    pub(super) fn fill<T>(&self, work: impl FnOnce(&mut Queue) -> T) -> T {
        let mut queue = self.queue();
        let was_ready = queue.ready(Instant::now());
        let result = work(&mut queue);
        let wake = !was_ready && !queue.changes.is_empty();
        let dead = std::mem::take(&mut queue.dead);
        drop(queue);
        drop(dead);
        if wake {
            self.filled.notify_all();
            if let Some(wake) = &*self.wake.lock().unwrap_or_else(PoisonError::into_inner) {
                wake();
            }
        }
        result
    }

    pub(super) fn take(&self) -> Option<Change> {
        self.queue().pop(Instant::now())
    }

    /// Waits until there is a change to take, for at most `budget`.
    pub(super) fn wait(&self, budget: Duration) -> bool {
        let deadline = Instant::now() + budget;
        let mut queue = self.queue();
        loop {
            let now = Instant::now();
            if queue.ready(now) {
                return true;
            }
            if now >= deadline {
                return false;
            }
            let until = queue.ready_at().map_or(deadline, |at| at.min(deadline));
            let waited = self.filled.wait_timeout(queue, until.saturating_duration_since(now));
            queue = waited.unwrap_or_else(PoisonError::into_inner).0;
        }
    }

    /// Forgets what is queued and takes nothing more.
    pub(super) fn close(&self) {
        let mut queue = self.queue();
        queue.closed = true;
        let dead = std::mem::take(&mut queue.changes);
        drop(queue);
        drop(dead);
    }

    #[cfg(feature = "tcp")]
    pub(super) fn ready(&self, now: Instant) -> bool {
        self.queue().ready(now)
    }

    #[cfg(feature = "tcp")]
    pub(super) fn ready_at(&self) -> Option<Instant> {
        self.queue().ready_at()
    }

    #[cfg(feature = "tcp")]
    pub(super) fn set_wake(&self, wake: Option<Wake>) {
        *self.wake.lock().unwrap_or_else(PoisonError::into_inner) = wake;
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// What is queued, as `kind path` lines.
    pub(in crate::fs::watch) fn lines(shared: &Shared) -> Vec<String> {
        shared
            .queue()
            .changes
            .iter()
            .map(|change| format!("{} {}", change.kind.name(), change.path.display()))
            .collect()
    }

    /// The reason each queued change gives.
    pub(in crate::fs::watch) fn reasons(shared: &Shared) -> Vec<Option<String>> {
        shared.queue().changes.iter().map(|change| change.message.clone()).collect()
    }

    fn queue(limit: usize) -> Queue {
        Queue::new(limit, PathBuf::from("root"))
    }

    fn kinds(queue: &Queue) -> Vec<(&'static str, &str)> {
        queue.changes.iter().map(|change| (change.kind.name(), change.path.to_str().unwrap())).collect()
    }

    #[test]
    fn a_full_queue_is_one_loss_and_goes_on_from_there() {
        let mut queue = queue(2);
        for (name, kept) in [("a", true), ("b", true), ("c", false)] {
            assert_eq!(queue.push(Change::new(Kind::Created, name.into())), kept);
        }
        assert_eq!(kinds(&queue), [("lost", "root")]);
        assert!(queue.push(Change::new(Kind::Created, "d".into())));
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
        assert_eq!(queue.moved_to("new".into(), Some(1)), Some("old".into()));
        assert_eq!(kinds(&queue), [("renamed", "new")]);
        assert_eq!(queue.changes[0].from.as_deref(), Some(Path::new("old")));
        // One file moved out of the folder and another into it are not one rename.
        queue.moved_from("out".into(), Some(2));
        assert_eq!(queue.moved_to("in".into(), Some(3)), None);
        queue.push(Change::new(Kind::Removed, "gone".into()));
        assert_eq!(queue.moved_to("other".into(), None), None);
        assert_eq!(
            kinds(&queue),
            [("renamed", "new"), ("removed", "out"), ("created", "in"), ("removed", "gone"), ("created", "other")]
        );
    }

    /// Windows numbers no renames, so a name nobody asked about has to part its neighbours.
    #[test]
    fn a_rename_out_of_sight_is_not_joined_to_the_next() {
        let mut queue = queue(8);
        queue.moved_from("settings".into(), None);
        queue.unpair();
        assert_eq!(queue.moved_to("settings".into(), None), None);
        assert_eq!(kinds(&queue), [("removed", "settings"), ("created", "settings")]);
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

    /// What FSEvents says of one side of a rename: made, renamed, changed.
    #[test]
    fn a_creation_held_is_taken_back_for_the_rename_it_was() {
        let mut queue = queue(8);
        queue.created_for_now("old".into());
        queue.take_back(Path::new("old"));
        queue.moved_from("old".into(), None);
        assert!(queue.is_leaving(Path::new("old")));
        queue.created_for_now("new".into());
        queue.take_back(Path::new("new"));
        assert_eq!(queue.moved_to("new".into(), None), Some("old".into()));
        assert_eq!(kinds(&queue), [("renamed", "new")]);
        // A creation held is no old name.
        queue.created_for_now("made".into());
        assert_eq!(queue.moved_to("other".into(), None), None);
        assert_eq!(kinds(&queue), [("renamed", "new"), ("created", "made"), ("created", "other")]);
    }

    #[test]
    fn a_reason_lasts_until_it_is_taken() {
        let mut queue = queue(4);
        queue.lose(Some("the reason".to_owned()));
        assert_eq!(queue.pop(Instant::now()).unwrap().message.as_deref(), Some("the reason"));
        queue.lose(None);
        assert_eq!(queue.changes[0].message, None);
    }

    #[test]
    fn a_file_renamed_to_its_own_name_is_changed() {
        let mut queue = queue(4);
        queue.moved_from("settings".into(), None);
        assert_eq!(queue.moved_to("settings".into(), None), Some("settings".into()));
        assert_eq!(kinds(&queue), [("changed", "settings")]);
    }

    #[test]
    fn writes_to_one_file_join_and_other_files_part_them() {
        let mut queue = queue(8);
        for name in ["a", "a", "b", "a"] {
            queue.push(Change::new(Kind::Changed, name.into()));
        }
        queue.push(Change::new(Kind::Created, "c".into()));
        queue.push(Change::new(Kind::Created, "c".into()));
        assert_eq!(kinds(&queue), [("changed", "a"), ("changed", "b"), ("changed", "a"), ("created", "c")]);
    }

    /// Two moves with no number to join them by are one rename only when said together.
    #[test]
    fn an_old_name_waits_for_the_new_one_only_a_moment() {
        let mut queue = queue(4);
        queue.moved_from("a".into(), None);
        queue.changes[0].half = Instant::now().checked_sub(Duration::from_millis(1));
        assert_eq!(queue.moved_to("b".into(), None), None);
        assert_eq!(kinds(&queue), [("removed", "a"), ("created", "b")]);
        // inotify's number joins them however late.
        let mut queue = self::queue(4);
        queue.moved_from("a".into(), Some(7));
        queue.changes[0].half = Instant::now().checked_sub(Duration::from_millis(1));
        assert_eq!(queue.moved_to("b".into(), Some(7)), Some("a".into()));
    }

    #[test]
    fn a_creation_held_too_long_is_not_taken_back() {
        let mut queue = queue(4);
        queue.created_for_now("a".into());
        queue.changes[0].half = Instant::now().checked_sub(Duration::from_millis(1));
        queue.take_back(Path::new("a"));
        assert!(!queue.is_leaving(Path::new("a")));
        assert_eq!(kinds(&queue), [("created", "a")]);
    }

    #[test]
    fn a_file_written_as_it_was_made_is_one_creation() {
        let mut queue = queue(4);
        for kind in [Kind::Created, Kind::Changed, Kind::Created, Kind::Changed] {
            queue.push(Change::new(kind, "a".into()));
        }
        if CREATION_LINGERS {
            assert_eq!(kinds(&queue), [("created", "a"), ("changed", "a"), ("created", "a"), ("changed", "a")]);
        } else {
            assert_eq!(kinds(&queue), [("created", "a")]);
        }
    }

    #[test]
    fn an_old_name_said_after_its_removal_still_waits_for_the_new_one() {
        let mut queue = queue(4);
        queue.push(Change::new(Kind::Removed, "a".into()));
        queue.moved_from("a".into(), None);
        assert_eq!(queue.moved_to("b".into(), None), Some("a".into()));
        assert_eq!(kinds(&queue), [("renamed", "b")]);
    }

    #[test]
    fn a_loss_for_want_of_room_keeps_the_reason_it_brought() {
        let mut queue = queue(1);
        queue.push(Change::new(Kind::Created, "a".into()));
        assert!(!queue.push(Change::lost("root".into(), Some("unreadable".to_owned()))));
        assert_eq!(queue.changes[0].message.as_deref(), Some("unreadable"));
    }
}
