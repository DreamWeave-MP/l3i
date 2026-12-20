//! `fs.watch` against the real file system: what each kind of change is reported as, saves that
//! replace the file, folders that fill as they appear, losses, polling, and cleanup.
//!
//! The systems differ in how many events one change is, and in their order, so these tests wait for
//! the change that has to come, and say which must never.

use std::path::{Path, PathBuf};

use l3i::Runtime;
use l3i::extension::{RuntimePlan, RuntimePolicy};
use l3i::fs::{FsExtension, READ_CAPABILITY, WRITE_CAPABILITY};

struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Scratch {
        let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("fs-watch-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Scratch(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// `root`, and `await(watcher, kind, path, from)`: takes changes until that one, and returns the
/// others as `kind path` lines. `settle(watcher)` takes changes until a short quiet time.
const HELPERS: &str = r"
    local function name(path) return (string.gsub(path, '\\', '/')) end
    local function await(watcher, kind, path, from)
        local passed = {}
        local deadline = os.clock() + 20
        while os.clock() < deadline do
            watcher:wait(200)
            local change = watcher:next()
            while change do
                if change.kind == kind and name(change.path) == path
                    and (from == nil or (change.from and name(change.from) == from)) then
                    return passed, change
                end
                table.insert(passed, change.kind .. ' ' .. name(change.path))
                change = watcher:next()
            end
        end
        error(`no {kind} {path}; saw {table.concat(passed, ', ')}`, 2)
    end
    local function settle(watcher)
        local seen = {}
        while watcher:wait(400) do
            local change = watcher:next()
            table.insert(seen, change.kind .. ' ' .. name(change.path))
        end
        return seen
    end
";

fn runtime_with(capabilities: &[&str]) -> Runtime {
    let mut policy = RuntimePolicy::new().compat_global("@dream/fs", "fs");
    for capability in capabilities {
        policy = policy.capability(capability);
    }
    Runtime::from_plan(&RuntimePlan::builder().policy(policy).extension(FsExtension).finalize().unwrap()).unwrap()
}

fn run(scratch: &Scratch, source: &str) {
    let root = scratch.0.display().to_string().replace('\\', "/");
    runtime_with(&[READ_CAPABILITY, WRITE_CAPABILITY])
        .exec(&format!("local root = {root:?}\n{HELPERS}\n{source}"))
        .unwrap();
}

#[test]
fn each_kind_of_change_is_reported() {
    let scratch = Scratch::new("kinds");
    run(
        &scratch,
        r"
        local watcher = assert(fs.watch(root, { recursive = true }))
        assert(watcher:next() == nil and watcher:wait(0) == false, 'nothing yet')
        assert(fs.writeFile(root .. '/a.txt', 'one'))
        await(watcher, 'created', root .. '/a.txt')
        settle(watcher)
        assert(fs.writeFile(root .. '/a.txt', 'two, longer'))
        await(watcher, 'changed', root .. '/a.txt')
        settle(watcher)
        assert(fs.remove(root .. '/a.txt'))
        await(watcher, 'removed', root .. '/a.txt')
        ",
    );
}

/// `FSEvents` doesn't say which names are one rename's.
#[cfg(not(target_os = "macos"))]
#[test]
fn a_rename_is_one_change_with_both_names() {
    let scratch = Scratch::new("rename");
    run(
        &scratch,
        r"
        assert(fs.writeFile(root .. '/a.txt', 'one'))
        local watcher = assert(fs.watch(root))
        assert(fs.rename(root .. '/a.txt', root .. '/b.txt'))
        local passed = await(watcher, 'renamed', root .. '/b.txt', root .. '/a.txt')
        for _, line in settle(watcher) do table.insert(passed, line) end
        for _, line in passed do
            assert(not string.find(line, '^created') and not string.find(line, '^removed'), line)
        end
        ",
    );
}

#[test]
fn a_file_stays_watched_through_saves_that_replace_it() {
    let scratch = Scratch::new("safe-save");
    run(
        &scratch,
        r"
        local path = root .. '/settings.toml'
        assert(fs.writeFile(path, 'a = 0'))
        local watcher = assert(fs.watch(path))
        for round = 1, 3 do
            assert(fs.writeFile(root .. '/settings.tmp', 'a = ' .. round))
            assert(fs.rename(root .. '/settings.tmp', path))
            assert(watcher:wait(20000), 'round ' .. round)
            for _, line in settle(watcher) do
                assert(string.sub(line, -#path) == path, line)
            end
        end
        assert(fs.writeFile(root .. '/neighbour.toml', ''))
        assert(#settle(watcher) == 0, 'a neighbour is not the file')
        assert(fs.writeFile(path, 'a = 4, in place'))
        await(watcher, 'changed', path)
        ",
    );
}

#[test]
fn a_new_folder_that_fills_at_once_is_seen_whole() {
    let scratch = Scratch::new("new-folder");
    run(
        &scratch,
        r"
        local watcher = assert(fs.watch(root, { recursive = true }))
        for round = 1, 5 do
            local folder = `{root}/new{round}/deeper`
            assert(fs.mkdir(folder, { recursive = true }))
            assert(fs.writeFile(folder .. '/file.txt', 'x'))
            await(watcher, 'created', folder .. '/file.txt')
        end
        ",
    );
}

#[test]
fn a_folder_moved_in_is_seen_whole() {
    let scratch = Scratch::new("moved-in");
    let outside = Scratch::new("moved-in-outside");
    let outside = outside.0.display().to_string().replace('\\', "/");
    run(
        &scratch,
        &format!(
            r"
        assert(fs.mkdir('{outside}/ready/deeper', {{ recursive = true }}))
        assert(fs.writeFile('{outside}/ready/deeper/file.txt', 'x'))
        local watcher = assert(fs.watch(root, {{ recursive = true }}))
        assert(fs.rename('{outside}/ready', root .. '/ready'))
        await(watcher, 'created', root .. '/ready')
        await(watcher, 'created', root .. '/ready/deeper/file.txt')
        -- And out again, with no new name to wait for.
        settle(watcher)
        assert(fs.rename(root .. '/ready', '{outside}/ready'))
        await(watcher, 'removed', root .. '/ready')
        "
        ),
    );
}

#[test]
fn recursion_and_exclusion_bound_what_is_seen() {
    let scratch = Scratch::new("bounds");
    run(
        &scratch,
        r"
        for _, folder in { 'src', 'target/debug' } do
            assert(fs.mkdir(`{root}/{folder}`, { recursive = true }))
        end
        local shallow = assert(fs.watch(root))
        local deep = assert(fs.watch(root, { recursive = true, exclude = { 'target' } }))
        assert(fs.writeFile(root .. '/target/debug/out', 'x'))
        assert(fs.writeFile(root .. '/src/main.jsl', 'x'))
        assert(fs.writeFile(root .. '/top', 'x'))
        local function check(passed, what)
            for _, line in passed do assert(not string.find(line, root .. what, 1, true), line) end
        end
        check(await(deep, 'created', root .. '/src/main.jsl'), '/target')
        check(await(deep, 'created', root .. '/top'), '/target')
        check(await(shallow, 'created', root .. '/top'), '/src/main.jsl')
        ",
    );
}

#[test]
fn a_full_queue_says_that_changes_were_lost() {
    let scratch = Scratch::new("lost");
    run(
        &scratch,
        r"
        local watcher = assert(fs.watch(root, { limit = 4 }))
        for index = 1, 50 do assert(fs.writeFile(`{root}/{index}`, 'x')) end
        await(watcher, 'lost', root)
        settle(watcher)
        assert(fs.writeFile(root .. '/after', 'x'))
        await(watcher, 'created', root .. '/after')
        ",
    );
}

#[test]
fn polling_sees_changes_too() {
    let scratch = Scratch::new("poll");
    run(
        &scratch,
        r"
        local watcher = assert(fs.watch(root, { recursive = true, poll = 50 }))
        assert(fs.writeFile(root .. '/a.txt', 'one'))
        await(watcher, 'created', root .. '/a.txt')
        assert(fs.remove(root .. '/a.txt'))
        await(watcher, 'removed', root .. '/a.txt')
        ",
    );
}

#[cfg(unix)]
#[test]
fn links_are_followed_only_when_asked_and_loops_end() {
    let scratch = Scratch::new("links");
    let outside = Scratch::new("links-outside");
    std::os::unix::fs::symlink(&outside.0, scratch.0.join("link")).unwrap();
    std::os::unix::fs::symlink(&scratch.0, scratch.0.join("loop")).unwrap();
    let outside = outside.0.display();
    run(
        &scratch,
        &format!(
            r"
        local watcher = assert(fs.watch(root, {{ recursive = true }}))
        assert(fs.writeFile('{outside}/unseen', 'x'))
        assert(fs.writeFile(root .. '/seen', 'x'))
        for _, line in await(watcher, 'created', root .. '/seen') do
            assert(not string.find(line, 'unseen'), line)
        end
        "
        ),
    );
}

#[test]
fn closing_ends_a_watcher_and_so_does_its_runtime() {
    let scratch = Scratch::new("close");
    run(
        &scratch,
        r"
        local watcher = assert(fs.watch(root))
        assert(watcher:isOpen() and string.find(tostring(watcher), ', open)', 1, true))
        assert(fs.writeFile(root .. '/a', 'x'))
        assert(watcher:wait(20000))
        assert(watcher:close() and not watcher:close() and not watcher:isOpen())
        for _, use in { function() watcher:next() end, function() watcher:wait(0) end } do
            local ok, problem = pcall(use)
            assert(not ok and string.find(problem, 'the watcher is closed', 1, true), problem)
        end
        ",
    );
    let runtime = runtime_with(&[READ_CAPABILITY]);
    runtime.exec(&format!("local watcher = assert(fs.watch({:?}))", scratch.0.display().to_string())).unwrap();
    runtime.shutdown();
}

/// The same folders by link and by name, so only following them tells.
#[cfg(any(target_os = "linux", target_os = "android"))]
#[test]
fn a_link_is_followed_when_asked() {
    let scratch = Scratch::new("followed");
    let outside = Scratch::new("followed-outside");
    std::os::unix::fs::symlink(&outside.0, scratch.0.join("link")).unwrap();
    std::fs::write(outside.0.join("file"), "x").unwrap();
    std::os::unix::fs::symlink(outside.0.join("file"), scratch.0.join("file")).unwrap();
    let outside = outside.0.display();
    run(
        &scratch,
        &format!(
            r"
        local tree = assert(fs.watch(root, {{ recursive = true, followLinks = true }}))
        local file = assert(fs.watch(root .. '/file', {{ followLinks = true }}))
        assert(fs.writeFile('{outside}/seen', 'x'))
        await(tree, 'created', root .. '/link/seen')
        assert(fs.writeFile('{outside}/file', 'longer'))
        await(file, 'changed', root .. '/file')
        "
        ),
    );
}

/// An installer's way to put a folder in place: fill it under another name, then rename it.
#[test]
fn a_folder_filled_and_renamed_at_once_is_seen_whole() {
    let scratch = Scratch::new("unpack");
    run(
        &scratch,
        r"
        local watcher = assert(fs.watch(root, { recursive = true }))
        for round = 1, 20 do
            local made, named = `{root}/tmp`, `{root}/final{round}`
            assert(fs.mkdir(made .. '/deep', { recursive = true }))
            assert(fs.writeFile(made .. '/deep/file', 'x'))
            assert(fs.rename(made, named))
            local deadline, seen, placed = os.clock() + 20, false, false
            -- Under either name, as long as the rename tells one from the other.
            while not (seen and placed) do
                assert(os.clock() < deadline, `round {round}: seen {seen}, placed {placed}`)
                watcher:wait(200)
                for change in function() return watcher:next() end do
                    local path = name(change.path)
                    assert(change.kind ~= 'lost')
                    seen = seen or change.kind == 'created' and string.find(path, '/deep/file', 1, true) ~= nil
                    placed = placed or path == named
                end
            end
        end
        ",
    );
}

/// Windows says nothing of a watched folder that gets another name.
#[cfg(unix)]
#[test]
fn a_watched_folder_that_moves_is_removed_and_silent_from_then_on() {
    let scratch = Scratch::new("moved");
    run(
        &scratch,
        r"
        assert(fs.mkdir(root .. '/conf'))
        assert(fs.writeFile(root .. '/conf/file', 'x'))
        local watchers = {
            [root .. '/conf'] = assert(fs.watch(root .. '/conf', { recursive = true })),
            [root .. '/conf/file'] = assert(fs.watch(root .. '/conf/file')),
        }
        assert(fs.rename(root .. '/conf', root .. '/conf.old'))
        for path, watcher in watchers do await(watcher, 'removed', path) end
        assert(fs.writeFile(root .. '/conf.old/file', 'longer'))
        for path, watcher in watchers do
            local rest = settle(watcher)
            assert(#rest == 0, `{path}: {table.concat(rest, ', ')}`)
        end
        ",
    );
}

#[cfg(unix)]
#[test]
fn polling_says_once_that_a_folder_is_unreadable_and_loses_nothing_for_it() {
    use std::os::unix::fs::PermissionsExt;

    let scratch = Scratch::new("unreadable");
    let closed = scratch.0.join("closed");
    std::fs::create_dir(&closed).unwrap();
    std::fs::set_permissions(&closed, std::fs::Permissions::from_mode(0o0)).unwrap();
    // Root reads it all the same.
    if std::fs::read_dir(&closed).is_err() {
        run(
            &scratch,
            r"
            local watcher = assert(fs.watch(root, { recursive = true, poll = 20 }))
            local lost = 0
            for round = 1, 10 do
                assert(fs.writeFile(`{root}/{round}`, 'x'))
                for _, line in await(watcher, 'created', `{root}/{round}`) do
                    if string.find(line, '^lost') then lost += 1 end
                end
            end
            assert(lost <= 1, `{lost} losses`)
            ",
        );
    }
    std::fs::set_permissions(&closed, std::fs::Permissions::from_mode(0o755)).unwrap();
}

#[test]
fn a_wait_never_outlasts_the_execution_time_limit() {
    use std::time::{Duration, Instant};

    let scratch = Scratch::new("limit");
    let runtime = runtime_with(&[READ_CAPABILITY]);
    runtime.set_limits(l3i::runtime::Limits { execution_time: Duration::from_millis(60), memory_bytes: 0 });
    let started = Instant::now();
    let error = runtime
        .exec(&format!("assert(fs.watch({:?})):wait(60000) while true do end", scratch.0.display().to_string()))
        .unwrap_err();
    assert!(started.elapsed() < Duration::from_secs(20), "{error}");
}

/// Threads and descriptors a watcher's end leaves behind, counted where the system shows them.
#[cfg(all(feature = "process", target_os = "linux"))]
#[test]
fn a_hundred_watchers_leave_nothing_open() {
    // Other tests open files of their own at the same time.
    if !crate::passed_in_a_child_process("fs_watch::a_hundred_watchers_leave_nothing_open") {
        let scratch = Scratch::new("leaks");
        let count = || {
            let of = |folder: &str| std::fs::read_dir(folder).unwrap().count();
            of("/proc/self/fd") + of("/proc/self/task")
        };
        let before = count();
        run(
            &scratch,
            "for _ = 1, 50 do assert(fs.watch(root, { recursive = true })):close() assert(fs.watch(root)) end",
        );
        // A watcher's threads end a moment after it does.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        while count() > before && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let after = count();
        assert!(after <= before, "{before} descriptors and threads before, {after} after");
    }
}

#[test]
fn what_cannot_be_watched_is_answered_and_what_is_wrong_raises() {
    let scratch = Scratch::new("refusals");
    run(
        &scratch,
        r"
        local watcher, message, kind = fs.watch(root .. '/missing')
        assert(watcher == nil and kind == 'notFound' and string.find(message, 'dream.fs.watch: ', 1, true), message)
        for problem, options in {
            ['exclude takes names'] = { exclude = { 'a/b' } },
            ['poll must be from'] = { poll = 0 },
            ['limit must be from'] = { limit = 0 },
            ['recursively'] = { recursively = true },
        } do
            local ok, said = pcall(fs.watch, root, options)
            assert(not ok and string.find(said, problem, 1, true), said)
        end
        local open = assert(fs.watch(root))
        local ok, said = pcall(open.wait, open, 60001)
        assert(not ok and string.find(said, 'from 0 to 60000', 1, true), said)
        ",
    );
    let denied = runtime_with(&[]).exec("fs.watch('.')").unwrap_err().to_string();
    assert!(denied.contains(READ_CAPABILITY), "{denied}");
}

#[cfg(feature = "tcp")]
#[test]
fn a_poller_wakes_for_a_watcher() {
    use l3i::tcp::TcpExtension;

    let scratch = Scratch::new("poller");
    let policy = RuntimePolicy::new()
        .compat_global("@dream/fs", "fs")
        .compat_global("@dream/tcp", "tcp")
        .capability(READ_CAPABILITY)
        .capability(WRITE_CAPABILITY);
    let plan = RuntimePlan::builder()
        .policy(policy)
        .extension(FsExtension)
        .extension(TcpExtension::default())
        .finalize()
        .unwrap();
    let runtime = Runtime::from_plan(&plan).unwrap();
    // A table of the host's: globals are sealed, so a script keeps handles in it.
    runtime.initialize("S = {}").unwrap();
    let file = scratch.0.join("late");
    runtime
        .exec(&format!(
            "S.watcher = assert(fs.watch({:?})) S.poller = tcp.poller({{ maxWaitMs = 20000 }}) \
             assert(S.poller:watch(S.watcher, 7, 'read') and S.poller:wait(0) == 0)",
            scratch.0.display().to_string()
        ))
        .unwrap();
    let writer = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(100));
        std::fs::write(file, "x").unwrap();
    });
    runtime
        .exec(
            "local watcher, poller = S.watcher, S.poller \
             local started = os.clock() \
             assert(poller:wait(20000) == 1 and os.clock() - started < 15, 'never woken') \
             assert(poller:next() == 7 and watcher:next()) \
             while watcher:wait(200) do watcher:next() end \
             assert(poller:wait(0) == 0, 'nothing left to read') \
             assert(watcher:close() and poller:wait(0) == 0)",
        )
        .unwrap();
    writer.join().unwrap();
}
