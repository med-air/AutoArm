"""Stop this user's GUI stack for this checkout before a replacement launch."""

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import signal
import time


@dataclass(frozen=True)
class Process:
    pid: int
    parent: int
    started: str
    state: str
    cwd: Path
    args: tuple


def read_process(pid, proc_root=Path('/proc')):
    directory = proc_root / str(pid)
    try:
        if directory.stat().st_uid != os.getuid():
            return None
        # comm may contain spaces and parentheses; fields after its final ')'
        # start with state, ppid, ... starttime (field 22).
        fields = (directory / 'stat').read_text().rsplit(')', 1)[1].split()
        args = tuple(os.fsdecode(arg) for arg in (directory / 'cmdline').read_bytes().split(b'\0') if arg)
        return Process(int(pid), int(fields[1]), fields[19], fields[0],
                       (directory / 'cwd').resolve(strict=True), args)
    except (OSError, ValueError, IndexError):
        return None


def processes():
    result = {}
    for directory in Path('/proc').iterdir():
        if directory.name.isdigit():
            process = read_process(int(directory.name))
            if process is not None:
                result[process.pid] = process
    return result


def process_kind(process, root, include_sam2s=True):
    """Use exact script/module arguments and checkout paths, never a substring kill."""
    args = process.args
    if not args or not Path(args[0]).name.startswith('python'):
        return None
    runtime = root / 'vppv_voice'
    gui = root / 'GUI_QT_English'
    # Qt changes cwd to vppv_voice after starting run.py.
    script = None if '-c' in args[1:3] or '-m' in args[1:3] else next(
        (arg for arg in args[1:] if arg.endswith('.py')), None)
    if script:
        path = Path(script)
        if not path.is_absolute():
            path = process.cwd / path
        if (path.resolve() == gui / 'run.py'
                or (script == 'run.py' and process.cwd == runtime)):
            return 'GUI'
        if include_sam2s and process.cwd == root and path.name == 'sam2s_socket_server.py':
            return 'SAM2S'
        if process.cwd == runtime and path.name == 'gui_screw_worker.py':
            return 'screw detector'
    if any(args[i:i + 3] == ('-m', 'uvicorn', 'backend.app:app') for i in range(len(args) - 2)):
        if process.cwd in {runtime, gui}:
            return 'backend'
    return None


def select_processes(snapshot, root, include_sam2s=True, exclude=()):
    excluded = set(exclude) | {os.getpid()}
    selected = {pid: process for pid, process in snapshot.items()
                if pid not in excluded and process_kind(process, root, include_sam2s)}
    # Capture Qt renderers and backend workers before terminating their parents.
    while True:
        children = {pid: process for pid, process in snapshot.items()
                    if pid not in excluded and pid not in selected and process.parent in selected}
        if not children:
            return selected
        selected.update(children)


def still_running(process):
    current = read_process(process.pid)
    return current is not None and current.started == process.started and current.state not in {'Z', 'X'}


def send_signal(process, signum):
    if not still_running(process):
        return
    # Pin the PID when the kernel/Python support pidfds, so PID reuse cannot
    # redirect a signal at an unrelated process.
    if hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal'):
        try:
            descriptor = os.pidfd_open(process.pid)
        except ProcessLookupError:
            return
        try:
            if still_running(process):
                try:
                    signal.pidfd_send_signal(descriptor, signum)
                except ProcessLookupError:
                    pass
        finally:
            os.close(descriptor)
    else:
        try:
            os.kill(process.pid, signum)
        except ProcessLookupError:
            pass


def wait_for_exit(selected, timeout):
    deadline = time.monotonic() + timeout
    while True:
        remaining = {pid: process for pid, process in selected.items() if still_running(process)}
        if not remaining or time.monotonic() >= deadline:
            return remaining
        time.sleep(.1)


def stop_stack(root, include_sam2s=True, timeout=5.0):
    root = root.resolve()
    selected = select_processes(processes(), root, include_sam2s)
    if not selected:
        print('[STACK_RESTART] No previous GUI stack found.', flush=True)
        return
    print('[STACK_RESTART] Stopping previous GUI stack: ' + ', '.join(map(str, sorted(selected))), flush=True)
    for process in selected.values():
        send_signal(process, signal.SIGTERM)
    remaining = wait_for_exit(selected, timeout)
    for process in remaining.values():
        print(f'[STACK_RESTART] Force-stopping unresponsive process {process.pid}', flush=True)
        send_signal(process, signal.SIGKILL)
    remaining = wait_for_exit(remaining, 2.0)
    if remaining:
        raise RuntimeError('Previous processes have not exited; replacement was not started: '
                           + ', '.join(map(str, sorted(remaining))))
    # Catch a child created while its old parent was shutting down.
    leftovers = select_processes(processes(), root, include_sam2s)
    if any(still_running(process) for process in leftovers.values()):
        raise RuntimeError('A GUI stack process appeared during shutdown; rerun the launcher.')
    print('[STACK_RESTART] Previous stack processes have exited.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    try:
        stop_stack(args.root)
    except (OSError, RuntimeError) as exc:
        parser.exit(1, f'[STACK_RESTART] {exc}\n')


if __name__ == '__main__':
    main()
