#!/usr/bin/env python3
"""Persistent non-interactive Slurm GPU session controller and queue CLI.

Supports dynamic GPU slot packing on N reserved GPUs:
- Queue experiments requesting any K GPUs (1 <= K <= N, default N).
- Multiple experiments whose combined GPU requests fit in N run concurrently on disjoint GPUs.
- Optional user-configured useful fallback runs as independent 1-GPU duplicate workers on
  every idle GPU (console output silenced to /dev/null by default), restarting cleanly if a
  worker exits. Starting a K-GPU experiment preempts ONLY those K GPUs, leaving fallback
  workers on the remaining (N - K) GPUs completely uninterrupted.
"""
import argparse
from datetime import datetime
import fcntl
import getpass
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess as sp
import sys
import time
import uuid

DEFAULT_BASE_DIR = Path.home() / '.cache' / 'gpu-runs'
DEFAULT_TIME_LIMIT = '5-00:00:00'
POLL_INTERVAL_SEC = 2.0


def now_iso():
    return datetime.now().isoformat(timespec='seconds')


def atomic_write_json(path, payload):
    path = Path(path)
    tmp = path.parent / f'.{path.name}.{uuid.uuid4().hex[:8]}.tmp'
    tmp.write_text(json.dumps(payload, indent=2) + '\n')
    os.replace(tmp, path)


def read_json(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return default


def parse_gpu_count(text):
    if not text:
        return 0
    for pattern in (r'gres/gpu(?::[^=,\s]+)?=(\d+)', r'gpu(?::[^:,\s]+)?:(\d+)'):
        match = re.search(pattern, text)
        if match:
            return int(match.group(1))
    return 0


def parse_env_pairs(pairs):
    result = {}
    for item in pairs or []:
        if '=' not in item:
            raise ValueError(f'Invalid --env value (expected KEY=VALUE): {item}')
        k, v = item.split('=', 1)
        if not k:
            raise ValueError(f'Empty key in --env: {item}')
        result[k] = v
    return result


def resolve_session_dir(session_arg=None, base_dir=None):
    if session_arg:
        p = Path(session_arg).expanduser().resolve()
        if not p.is_dir():
            raise FileNotFoundError(f'Session directory not found: {p}')
        return p
    base = Path(base_dir).expanduser().resolve() if base_dir else DEFAULT_BASE_DIR
    current = base / 'current'
    if current.exists():
        return current.resolve()
    raise FileNotFoundError(
        f'No active session found at {current}. Pass a session directory explicitly or run submit_gpu_session.py first.'
    )


def discover_allocated_gpus():
    """Return ordered list of GPU ID strings assigned to this allocation."""
    raw = os.environ.get('CUDA_VISIBLE_DEVICES', '').strip()
    if raw:
        ids = [x.strip() for x in raw.split(',') if x.strip()]
        if ids:
            return ids
    count = int(os.environ.get('SESSION_GPU_COUNT', '0') or '0')
    if count > 0:
        return [str(i) for i in range(count)]
    return ['0']


def get_running_gpu_count(user):
    """Query Slurm for total RUNNING GPUs held by user. Returns None if squeue is unavailable."""
    if not shutil.which('squeue'):
        return None
    try:
        out = sp.check_output(
            ['squeue', '-u', user, '-t', 'RUNNING', '-h', '-o', '%i|%b'],
            text=True,
            timeout=20,
        )
    except sp.SubprocessError:
        return None
    total = 0
    for line in out.splitlines():
        if not line.strip():
            continue
        job_id, tres = line.split('|', 1)
        n = parse_gpu_count(tres)
        if n == 0 and shutil.which('scontrol'):
            try:
                info = sp.check_output(['scontrol', 'show', 'job', '-o', job_id], text=True, timeout=20)
                fields = dict(re.findall(r'(\w+)=(\S+)', info))
                n = parse_gpu_count(fields.get('AllocTRES', '')) or parse_gpu_count(fields.get('ReqTRES', ''))
            except sp.SubprocessError:
                n = 0
        total += n
    return total


def update_current_link(base_dir, session_dir):
    """Atomically point <base_dir>/current to session_dir."""
    base_dir = Path(base_dir)
    current = base_dir / 'current'
    tmp_link = base_dir / f'.current.{uuid.uuid4().hex[:8]}'
    os.symlink(str(session_dir), tmp_link)
    os.replace(tmp_link, current)


def locate_submit_script(session_dir, explicit_path=None):
    sub = read_json(Path(session_dir) / 'submission.json', {}) or {}
    for cand in (
        Path(explicit_path) if explicit_path else None,
        Path(sub['script_origin']) / 'submit_gpu_session.py' if sub.get('script_origin') else None,
        Path(os.environ['SESSION_SCRIPT_ORIGIN']) / 'submit_gpu_session.py' if os.environ.get('SESSION_SCRIPT_ORIGIN') else None,
        Path(__file__).resolve().with_name('submit_gpu_session.py'),
    ):
        if cand is not None and cand.is_file():
            return cand
    return None


def get_slurm_job_info(job_id):
    if not job_id or not shutil.which('squeue'):
        return None
    try:
        out = sp.check_output(
            ['squeue', '-j', str(job_id), '-h', '-o', '%i|%T|%M|%l|%L|%N|%P|%R'],
            text=True,
            timeout=15,
        ).strip()
    except sp.SubprocessError:
        return None
    if not out:
        return {'job_id': str(job_id), 'state': 'NOT_IN_QUEUE'}
    parts = out.splitlines()[0].split('|', 7)
    if len(parts) >= 8:
        return {
            'job_id': parts[0],
            'state': parts[1],
            'elapsed': parts[2],
            'time_limit': parts[3],
            'time_left': parts[4],
            'node': parts[5],
            'partition': parts[6],
            'reason': parts[7],
        }
    return {
        'job_id': parts[0],
        'state': parts[1] if len(parts) > 1 else 'UNKNOWN',
        'elapsed': parts[2] if len(parts) > 2 else '',
        'time_limit': '',
        'time_left': '',
        'node': parts[3] if len(parts) > 3 else '',
        'partition': parts[4] if len(parts) > 4 else '',
        'reason': parts[5] if len(parts) > 5 else '',
    }


def is_slurm_info_live(info):
    """Return True if PENDING/RUNNING/CONFIGURING, False if not in queue/finished, None if unknown."""
    if info is None:
        return None
    state = (info.get('state') or '').upper()
    return state in ('PENDING', 'RUNNING', 'CONFIGURING')


def cancel_slurm_job(job_id):
    """Best-effort scancel for job_id; returns (ok, error_message_or_none)."""
    if not job_id:
        return False, 'no_job_id'
    if not shutil.which('scancel'):
        return False, 'scancel_not_found'
    proc = sp.run(['scancel', str(job_id)], text=True, capture_output=True, timeout=20)
    if proc.returncode == 0:
        return True, None
    err = (proc.stderr or proc.stdout or f'rc={proc.returncode}').strip()
    return False, err


def ensure_standby(session_dir, submit_script=None, force=False):
    """Ensure session_dir has a single live pending standby job (--dependency=afterany:<job_id>)."""
    session_dir = Path(session_dir).expanduser().resolve()
    lock_path = session_dir / '.standby.lock'
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)

        if (session_dir / '.drain').exists():
            return {'action': 'skipped', 'reason': 'draining'}

        sub = read_json(session_dir / 'submission.json', {}) or {}
        job_id = sub.get('job_id') or os.environ.get('SLURM_JOB_ID')
        if not job_id:
            return {'action': 'skipped', 'reason': 'no_job_id'}

        standby_enabled = bool(sub.get('standby_enabled', True))
        if not standby_enabled and not force:
            return {'action': 'skipped', 'reason': 'standby_disabled'}

        existing = read_json(session_dir / 'standby.json')
        if existing and existing.get('job_id'):
            info = get_slurm_job_info(existing['job_id'])
            live = is_slurm_info_live(info)
            if live is True:
                return {
                    'action': 'reused',
                    'job_id': str(existing['job_id']),
                    'directory': existing.get('directory'),
                    'after_job': str(job_id),
                    'slurm': info,
                }
            if live is None:
                return {'action': 'skipped', 'reason': 'slurm_unavailable'}

        if not shutil.which('sbatch') or not shutil.which('squeue'):
            return {'action': 'skipped', 'reason': 'slurm_unavailable'}

        origin = locate_submit_script(session_dir, submit_script)
        if origin is None:
            return {'action': 'error', 'reason': 'submit_script_not_found'}

        cmd = [
            sys.executable, str(origin),
            '--gpus', str(sub.get('gpus', 4)),
            '--model', str(sub.get('model', 'H100')),
            '--time', str(sub.get('time_limit') or DEFAULT_TIME_LIMIT),
            '--idle-seconds', str(sub.get('idle_seconds', 0)),
            '--max-quota', str(sub.get('max_quota', 5)),
            '--base-dir', str(sub.get('base_dir') or session_dir.parent),
            '--after', str(job_id),
            '--force-new',
            '--is-standby',
            '--predecessor-dir', str(session_dir),
            '--no-update-current',
        ]
        if sub.get('partitions'):
            cmd.extend(['--partition', str(sub['partitions'])])
        if sub.get('node'):
            cmd.extend(['--node', str(sub['node'])])
        if sub.get('exclude'):
            cmd.extend(['--exclude', str(sub['exclude'])])
        if sub.get('cpus') is not None:
            cmd.extend(['--cpus', str(sub['cpus'])])
        if sub.get('memory'):
            cmd.extend(['--mem', str(sub['memory'])])

        try:
            out = sp.check_output(cmd, text=True, stderr=sp.PIPE, timeout=45)
        except sp.CalledProcessError as exc:
            err = (exc.stderr or exc.output or str(exc)).strip()
            return {'action': 'error', 'reason': f'sbatch_failed: {err}'}
        except (OSError, sp.SubprocessError) as exc:
            return {'action': 'error', 'reason': f'sbatch_failed: {exc}'}

        new_sub = json.loads(out)
        new_dir = Path(new_sub['directory'])
        src_fb = session_dir / 'fallback.json'
        if src_fb.is_file() and not (new_dir / 'fallback.json').exists():
            shutil.copy2(src_fb, new_dir / 'fallback.json')

        standby_info = {
            'job_id': str(new_sub['job_id']),
            'directory': str(new_dir),
            'after_job': str(job_id),
            'time_limit': new_sub.get('time_limit') or sub.get('time_limit') or DEFAULT_TIME_LIMIT,
            'created_at': now_iso(),
        }
        atomic_write_json(session_dir / 'standby.json', standby_info)
        return {'action': 'created', **standby_info}


def promote_standby_on_start(session_dir, sub):
    """When a pending standby session starts running, promote current and migrate predecessor state."""
    session_dir = Path(session_dir).expanduser().resolve()
    base_dir = Path(sub.get('base_dir') or session_dir.parent).expanduser().resolve()
    pred_raw = sub.get('predecessor_dir')
    pred_dir = Path(pred_raw).expanduser().resolve() if pred_raw else None

    promoted = False
    current_link = base_dir / 'current'
    should_promote = False
    if not current_link.exists() and not current_link.is_symlink():
        should_promote = True
    elif current_link.is_symlink():
        try:
            target = current_link.resolve()
        except OSError:
            target = None
        if target is None or not target.is_dir() or (pred_dir is not None and target == pred_dir):
            should_promote = True
    if should_promote:
        update_current_link(base_dir, session_dir)
        promoted = True

    migrated = []
    synced_fallback = False
    if pred_dir and pred_dir.is_dir() and pred_dir != session_dir:
        pred_queue = pred_dir / 'queue'
        cur_queue = session_dir / 'queue'
        cur_queue.mkdir(parents=True, exist_ok=True)
        if pred_queue.is_dir():
            for qfile in sorted(pred_queue.glob('*.json')):
                dest = cur_queue / qfile.name
                if not dest.exists():
                    try:
                        os.replace(qfile, dest)
                        migrated.append(qfile.stem)
                    except OSError:
                        pass

        pred_fb = pred_dir / 'fallback.json'
        pred_cleared = pred_dir / '.fallback_cleared'
        cur_fb = session_dir / 'fallback.json'
        if pred_cleared.is_file() and (not cur_fb.is_file() or pred_cleared.stat().st_mtime >= cur_fb.stat().st_mtime):
            if cur_fb.is_file():
                cur_fb.unlink()
                synced_fallback = True
        elif pred_fb.is_file() and (not cur_fb.is_file() or pred_fb.stat().st_mtime > cur_fb.stat().st_mtime):
            shutil.copy2(pred_fb, cur_fb)
            synced_fallback = True

    return {
        'promoted_current': promoted,
        'migrated_queue_items': migrated,
        'synced_fallback': synced_fallback,
    }


def terminate_process_group(proc, grace_sec=15.0):
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + grace_sec
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.25)
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=5)
    except sp.TimeoutExpired:
        pass


def list_queued_files(session_dir):
    queue_dir = Path(session_dir) / 'queue'
    if not queue_dir.is_dir():
        return []
    return sorted(
        p for p in queue_dir.iterdir()
        if p.is_file() and p.suffix == '.json' and not p.name.startswith('.')
    )


def requested_gpus_for_spec(spec, total_gpus):
    req = spec.get('gpus') or spec.get('max_gpus')
    if req is None:
        return total_gpus
    req = int(req)
    return max(1, min(req, total_gpus))


def claim_item(session_dir, queue_file):
    item_id = queue_file.stem
    run_dir = Path(session_dir) / 'runs' / item_id
    run_dir.mkdir(parents=True, exist_ok=True)
    spec_path = run_dir / 'spec.json'
    os.replace(queue_file, spec_path)
    return item_id, run_dir, json.loads(spec_path.read_text())


def launch_main_item(session_dir, item_id, run_dir, spec, assigned_gpus, master_port):
    script = spec['script']
    cwd = spec['cwd']
    log_path = run_dir / 'output.log'
    started_ts = time.time()
    started_at = now_iso()

    env = dict(os.environ)
    env.setdefault('UV_NO_SYNC', '1')
    env['GPU_SESSION_DIR'] = str(session_dir)
    env['GPU_SESSION_ITEM_ID'] = item_id
    env['CUDA_VISIBLE_DEVICES'] = ','.join(assigned_gpus)
    env['NUM_GPUS'] = str(len(assigned_gpus))
    env['MASTER_PORT'] = str(master_port)
    for k, v in (spec.get('env') or {}).items():
        env[str(k)] = str(v)

    log_f = log_path.open('wb')
    header = (
        f'=== gpu-session item {item_id} ===\n'
        f'Started:  {started_at}\n'
        f'Script:   {script}\n'
        f'CWD:      {cwd}\n'
        f'GPUs:     {env["CUDA_VISIBLE_DEVICES"]} ({len(assigned_gpus)} card(s))\n'
        f'Port:     {master_port}\n'
        f'====================================\n\n'
    ).encode()
    log_f.write(header)
    log_f.flush()

    proc = sp.Popen(
        ['bash', script],
        cwd=cwd,
        env=env,
        stdin=sp.DEVNULL,
        stdout=log_f,
        stderr=sp.STDOUT,
        start_new_session=True,
    )
    record = {
        'item_id': item_id,
        'name': spec.get('name') or Path(script).name,
        'script': script,
        'cwd': cwd,
        'env_overrides': spec.get('env') or {},
        'gpus_requested': len(assigned_gpus),
        'assigned_gpus': list(assigned_gpus),
        'cuda_visible_devices': env['CUDA_VISIBLE_DEVICES'],
        'master_port': master_port,
        'pid': proc.pid,
        'status': 'running',
        'started_at': started_at,
        'log_path': str(log_path),
    }
    atomic_write_json(run_dir / 'result.json', record)
    print(
        f'[{started_at}] START {item_id} ({record["name"]}) gpus=[{env["CUDA_VISIBLE_DEVICES"]}] -> {log_path}',
        flush=True,
    )
    return {
        'item_id': item_id,
        'run_dir': run_dir,
        'proc': proc,
        'log_fh': log_f,
        'gpus': list(assigned_gpus),
        'started_ts': started_ts,
        'record': record,
    }


def finalize_main_item(active, interrupted=False):
    rc = active['proc'].wait()
    try:
        active['log_fh'].close()
    except OSError:
        pass
    finished_at = now_iso()
    duration_sec = round(time.time() - active['started_ts'], 2)
    final_status = 'done' if rc == 0 else ('interrupted' if interrupted else 'failed')
    record = active['record']
    record.update({
        'status': final_status,
        'exit_code': rc,
        'finished_at': finished_at,
        'duration_sec': duration_sec,
    })
    atomic_write_json(active['run_dir'] / 'result.json', record)
    print(
        f'[{finished_at}] END {active["item_id"]} status={final_status} rc={rc} '
        f'duration={duration_sec}s gpus=[{",".join(active["gpus"])}]',
        flush=True,
    )
    return record


def cmd_run(args):
    session_dir = Path(args.session_dir).expanduser().resolve()
    (session_dir / 'queue').mkdir(parents=True, exist_ok=True)
    (session_dir / 'runs').mkdir(parents=True, exist_ok=True)

    shutdown = {'flag': False}

    def handle_signal(signum, _frame):
        shutdown['flag'] = True
        print(f'[{now_iso()}] Received signal {signum}; shutting down controller cleanly.', flush=True)

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    user = getpass.getuser()
    sub = read_json(session_dir / 'submission.json', {}) or {}
    job_id = os.environ.get('SLURM_JOB_ID') or sub.get('job_id')
    node = os.uname().nodename
    all_gpus = discover_allocated_gpus()
    total_gpus = len(all_gpus)
    idle_seconds = int(os.environ.get('SESSION_IDLE_SECONDS', '0'))
    max_quota = int(os.environ.get('SESSION_MAX_QUOTA', '5'))
    gpu_model = os.environ.get('SESSION_GPU_MODEL', sub.get('model', 'unknown'))
    time_limit = os.environ.get('SESSION_TIME_LIMIT') or sub.get('time_limit') or DEFAULT_TIME_LIMIT
    is_standby = bool(sub.get('is_standby', os.environ.get('SESSION_IS_STANDBY') == '1'))
    standby_enabled = bool(sub.get('standby_enabled', os.environ.get('SESSION_STANDBY_ENABLED', '1') != '0'))
    started_at = now_iso()
    started_mono = time.monotonic()

    state = {
        'job_id': job_id,
        'user': user,
        'node': node,
        'pid': os.getpid(),
        'cuda_visible_devices': ','.join(all_gpus),
        'gpu_count': total_gpus,
        'gpu_model': gpu_model,
        'time_limit': time_limit,
        'is_standby': is_standby,
        'standby_enabled': standby_enabled,
        'standby_job_id': (read_json(session_dir / 'standby.json') or {}).get('job_id'),
        'standby_warning': None,
        'max_quota': max_quota,
        'idle_seconds': idle_seconds,
        'started_at': started_at,
        'state': 'starting',
        'active_items': [],
        'current_item': None,
        'idle_gpus': list(all_gpus),
        'idle_since': None,
        'completed_count': 0,
        'failed_count': 0,
        'fallback_active': False,
        'fallback_gpus': [],
        'fallback_pids': {},
        'fallback_silent': True,
        'fallback_log': None,
        'fallback_warning': None,
        'last_heartbeat': now_iso(),
    }
    atomic_write_json(session_dir / 'state.json', state)

    if not args.skip_quota_check:
        running_gpus = get_running_gpu_count(user)
        if running_gpus is not None and running_gpus > max_quota:
            msg = f'Quota exceeded at runtime: {running_gpus} RUNNING GPUs > max_quota={max_quota}. Aborting session.'
            print(f'[{now_iso()}] ERROR: {msg}', file=sys.stderr, flush=True)
            state.update({'state': 'aborted_quota', 'error': msg, 'last_heartbeat': now_iso()})
            atomic_write_json(session_dir / 'state.json', state)
            return 2

    if is_standby:
        promo = promote_standby_on_start(session_dir, sub)
        print(
            f'[{now_iso()}] Standby takeover active: promoted_current={promo["promoted_current"]} '
            f'migrated_queue={len(promo["migrated_queue_items"])} synced_fallback={promo["synced_fallback"]}',
            flush=True,
        )
        if standby_enabled and not args.skip_standby_chain and not (session_dir / '.drain').exists():
            sb_res = ensure_standby(session_dir)
            if sb_res.get('action') in ('created', 'reused'):
                state['standby_job_id'] = sb_res.get('job_id')
                state['standby_warning'] = None
                print(
                    f'[{now_iso()}] Chained standby job {sb_res.get("job_id")} ({sb_res.get("action")})',
                    flush=True,
                )
            elif sb_res.get('action') == 'error':
                state['standby_warning'] = (
                    f'Auto-chain standby failed ({sb_res.get("reason")}); '
                    f'run "gpu_session.py ensure-standby" or "add" on the login node.'
                )
                print(f'[{now_iso()}] WARNING: {state["standby_warning"]}', file=sys.stderr, flush=True)
        atomic_write_json(session_dir / 'state.json', state)

    active_jobs = {}       # item_id -> active dict
    fallback_workers = {}  # gpu_id -> {'proc': Popen, 'log_fh': fh|None}
    fallback_backoff = {}  # gpu_id -> {'next_allowed': float, 'failures': int}
    idle_since_mono = None
    port_counter = 0

    def next_master_port():
        nonlocal port_counter
        base = 29500 + ((os.getpid() + port_counter * 17) % 800)
        port_counter += 1
        return base

    def main_used_gpu_set():
        used = set()
        for a in active_jobs.values():
            used.update(a['gpus'])
        return used

    def free_gpus_for_main():
        used = main_used_gpu_set()
        return [g for g in all_gpus if g not in used]

    def stop_fallback_gpu(gpu_id):
        worker = fallback_workers.pop(gpu_id, None)
        if worker is None:
            return
        terminate_process_group(worker['proc'], grace_sec=15.0)
        if worker['log_fh'] is not None:
            try:
                worker['log_fh'].close()
            except OSError:
                pass

    def stop_fallback_gpus(gpu_ids):
        for g in list(gpu_ids):
            stop_fallback_gpu(g)

    def stop_all_fallbacks():
        stop_fallback_gpus(list(fallback_workers.keys()))

    def sync_state(status_label):
        used = main_used_gpu_set()
        fb_gpu_list = [g for g in all_gpus if g in fallback_workers]
        idle_list = [g for g in all_gpus if g not in used and g not in fallback_workers]
        active_summary = [
            {
                'item_id': iid,
                'name': a['record']['name'],
                'gpus': a['gpus'],
                'pid': a['proc'].pid,
                'started_at': a['record']['started_at'],
            }
            for iid, a in active_jobs.items()
        ]
        sb_meta = read_json(session_dir / 'standby.json') or {}
        state.update({
            'state': status_label,
            'active_items': active_summary,
            'current_item': active_summary[0]['item_id'] if active_summary else None,
            'idle_gpus': idle_list,
            'fallback_active': bool(fallback_workers),
            'fallback_gpus': fb_gpu_list,
            'fallback_pids': {g: fallback_workers[g]['proc'].pid for g in fb_gpu_list},
            'standby_job_id': sb_meta.get('job_id') or state.get('standby_job_id'),
            'session_age_hours': round((time.monotonic() - started_mono) / 3600.0, 2),
            'last_heartbeat': now_iso(),
        })
        atomic_write_json(session_dir / 'state.json', state)

    try:
        while not shutdown['flag']:
            # 1. Reap finished main experiments.
            finished_ids = [iid for iid, a in active_jobs.items() if a['proc'].poll() is not None]
            for iid in finished_ids:
                rec = finalize_main_item(active_jobs.pop(iid), interrupted=False)
                if rec['status'] == 'done':
                    state['completed_count'] += 1
                else:
                    state['failed_count'] += 1

            # 2. Schedule queued main experiments in strict head-of-line FIFO order whenever
            #    enough GPUs are free from other main experiments (preempting ONLY those K fallback GPUs).
            while not shutdown['flag']:
                qfiles = list_queued_files(session_dir)
                if not qfiles:
                    break
                head = qfiles[0]
                spec = read_json(head)
                if spec is None:
                    break
                need = requested_gpus_for_spec(spec, total_gpus)
                avail = free_gpus_for_main()
                if len(avail) < need:
                    break
                assigned = avail[:need]
                # Preempt ONLY the fallback workers occupying the newly assigned GPUs.
                stop_fallback_gpus([g for g in assigned if g in fallback_workers])
                item_id, run_dir, claimed_spec = claim_item(session_dir, head)
                active_jobs[item_id] = launch_main_item(
                    session_dir, item_id, run_dir, claimed_spec, assigned, next_master_port()
                )
                idle_since_mono = None
                state['idle_since'] = None

            # 3. Check drain sentinel once no main jobs are active and queue is empty.
            if not active_jobs and not list_queued_files(session_dir) and (session_dir / '.drain').exists():
                stop_all_fallbacks()
                sync_state('drained')
                print(f'[{now_iso()}] Drain sentinel present and queue empty; exiting cleanly.', flush=True)
                return 0

            # 4. Manage independent 1-GPU silent duplicate fallback workers on every idle GPU.
            fb_cfg = read_json(session_dir / 'fallback.json')
            leftover_gpus = free_gpus_for_main()
            leftover_set = set(leftover_gpus)
            draining = (session_dir / '.drain').exists()

            fb_sig = None
            if fb_cfg:
                fb_sig = (
                    fb_cfg.get('script', ''),
                    fb_cfg.get('cwd') or str(session_dir),
                    tuple(sorted((fb_cfg.get('env') or {}).items())),
                    bool(fb_cfg.get('silent', True)),
                )

            # Reap exited fallback workers or stop workers if fallback was cleared/changed/draining.
            for g in list(fallback_workers.keys()):
                worker = fallback_workers[g]
                rc = worker['proc'].poll()
                if rc is not None:
                    stop_fallback_gpu(g)
                    bo = fallback_backoff.setdefault(g, {'next_allowed': 0.0, 'failures': 0})
                    if rc == 0:
                        bo['failures'] = 0
                        delay = int((fb_cfg or {}).get('restart_delay_sec', 5))
                        state['fallback_warning'] = None
                    else:
                        bo['failures'] += 1
                        delay = min(300, 30 * bo['failures'])
                        state['fallback_warning'] = (
                            f'Fallback on GPU {g} exited with rc={rc} ({bo["failures"]}x); backing off {delay}s'
                        )
                    bo['next_allowed'] = time.monotonic() + delay
                elif fb_cfg is None or draining or g not in leftover_set or worker.get('sig') != fb_sig:
                    stop_fallback_gpu(g)
                    if fb_cfg is not None and worker.get('sig') != fb_sig:
                        fallback_backoff.pop(g, None)

            # Launch a 1-GPU silent fallback worker on each idle GPU that does not have one yet.
            if fb_cfg and not draining:
                fb_script = fb_cfg.get('script', '')
                fb_cwd = fb_cfg.get('cwd') or str(session_dir)
                if fb_script and Path(fb_script).is_file():
                    silent = bool(fb_cfg.get('silent', True))
                    state['fallback_silent'] = silent
                    for g in leftover_gpus:
                        if g in fallback_workers:
                            continue
                        bo = fallback_backoff.get(g)
                        if bo and time.monotonic() < bo['next_allowed']:
                            continue
                        fb_env = dict(os.environ)
                        fb_env.setdefault('UV_NO_SYNC', '1')
                        fb_env['GPU_SESSION_DIR'] = str(session_dir)
                        fb_env['GPU_SESSION_FALLBACK'] = '1'
                        fb_env['GPU_SESSION_FALLBACK_GPU'] = str(g)
                        fb_env['CUDA_VISIBLE_DEVICES'] = str(g)
                        fb_env['NUM_GPUS'] = '1'
                        fb_env['MASTER_PORT'] = str(next_master_port())
                        for k, v in (fb_cfg.get('env') or {}).items():
                            fb_env[str(k)] = str(v)

                        log_fh = None
                        if silent:
                            stdout_dest = sp.DEVNULL
                        else:
                            fb_log = session_dir / 'runs' / f'fallback-gpu{g}-{datetime.now().strftime("%Y%m%d-%H%M%S")}.log'
                            log_fh = fb_log.open('wb')
                            stdout_dest = log_fh
                            state['fallback_log'] = str(fb_log)

                        proc = sp.Popen(
                            ['bash', fb_script],
                            cwd=fb_cwd,
                            env=fb_env,
                            stdin=sp.DEVNULL,
                            stdout=stdout_dest,
                            stderr=sp.STDOUT,
                            start_new_session=True,
                        )
                        fallback_workers[g] = {'proc': proc, 'log_fh': log_fh, 'sig': fb_sig}
                        idle_since_mono = None
                        state['idle_since'] = None
                else:
                    state['fallback_warning'] = f'Fallback script missing: {fb_script}'

            # 5. Update heartbeat & handle idle timeout (only when NO main job and NO fallback are running).
            if active_jobs:
                idle_since_mono = None
                state['idle_since'] = None
                state['idle_elapsed_sec'] = 0.0
                sync_state('running')
            elif fallback_workers:
                idle_since_mono = None
                state['idle_since'] = None
                state['idle_elapsed_sec'] = 0.0
                sync_state('fallback')
            else:
                if idle_since_mono is None:
                    idle_since_mono = time.monotonic()
                    state['idle_since'] = now_iso()
                idle_elapsed = time.monotonic() - idle_since_mono
                state['idle_elapsed_sec'] = round(idle_elapsed, 1)
                sync_state('idle')
                if idle_seconds > 0 and idle_elapsed >= idle_seconds:
                    print(f'[{now_iso()}] Idle timeout ({idle_seconds}s) reached; exiting cleanly.', flush=True)
                    sync_state('idle_timeout')
                    return 0

            time.sleep(args.poll_interval)
    finally:
        stop_all_fallbacks()
        for iid in list(active_jobs.keys()):
            a = active_jobs.pop(iid)
            terminate_process_group(a['proc'], grace_sec=20.0)
            finalize_main_item(a, interrupted=True)
            state['failed_count'] += 1
        if state.get('state') not in ('drained', 'idle_timeout', 'aborted_quota'):
            sync_state('stopped')

    return 0


def cmd_add(args):
    session_dir = resolve_session_dir(args.session_dir, args.base_dir)
    script_path = Path(args.script).expanduser().resolve()
    if not script_path.is_file():
        raise FileNotFoundError(f'Experiment script not found: {script_path}')
    cwd_path = Path(args.cwd).expanduser().resolve() if args.cwd else Path.cwd().resolve()
    if not cwd_path.is_dir():
        raise FileNotFoundError(f'Working directory not found: {cwd_path}')

    gpus_req = args.gpus if args.gpus is not None else args.max_gpus
    if gpus_req is not None:
        if gpus_req < 1:
            raise ValueError(f'--gpus must be >= 1 (got {gpus_req})')
        sub = read_json(session_dir / 'submission.json', {}) or {}
        alloc = sub.get('gpus')
        if alloc and gpus_req > int(alloc):
            raise ValueError(f'Requested {gpus_req} GPUs, but session only holds {alloc} GPUs')

    env_overrides = parse_env_pairs(args.env)
    ts_ms = int(time.time() * 1000)
    short_id = uuid.uuid4().hex[:6]
    safe_name = re.sub(r'[^A-Za-z0-9._-]+', '_', args.name or script_path.stem).strip('_')[:40]
    item_id = f'{ts_ms}-{safe_name}-{short_id}'

    spec = {
        'item_id': item_id,
        'name': args.name or script_path.stem,
        'script': str(script_path),
        'cwd': str(cwd_path),
        'env': env_overrides,
        'gpus': gpus_req,
        'queued_at': now_iso(),
    }
    queue_dir = session_dir / 'queue'
    queue_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(queue_dir / f'{item_id}.json', spec)

    standby_res = None
    if not getattr(args, 'no_ensure_standby', False):
        standby_res = ensure_standby(session_dir)

    out = {
        'queued': True,
        'item_id': item_id,
        'gpus': gpus_req or 'all',
        'session_dir': str(session_dir),
        'script': str(script_path),
        'cwd': str(cwd_path),
        'log_path': str(session_dir / 'runs' / item_id / 'output.log'),
        'standby': standby_res,
    }
    print(json.dumps(out, indent=2))
    return 0


def cmd_set_fallback(args):
    session_dir = resolve_session_dir(args.session_dir, args.base_dir)
    script_path = Path(args.script).expanduser().resolve()
    if not script_path.is_file():
        raise FileNotFoundError(f'Fallback script not found: {script_path}')
    cwd_path = Path(args.cwd).expanduser().resolve() if args.cwd else Path.cwd().resolve()
    cfg = {
        'script': str(script_path),
        'cwd': str(cwd_path),
        'env': parse_env_pairs(args.env),
        'silent': not args.debug_log,
        'min_gpus': args.min_gpus,
        'restart_delay_sec': args.restart_delay,
        'updated_at': now_iso(),
    }
    cleared_marker = session_dir / '.fallback_cleared'
    if cleared_marker.exists():
        cleared_marker.unlink()
    atomic_write_json(session_dir / 'fallback.json', cfg)

    synced_standby = False
    sb = read_json(session_dir / 'standby.json') or {}
    if sb.get('directory') and Path(sb['directory']).is_dir():
        sb_dir = Path(sb['directory'])
        if (sb_dir / '.fallback_cleared').exists():
            (sb_dir / '.fallback_cleared').unlink()
        atomic_write_json(sb_dir / 'fallback.json', cfg)
        synced_standby = True

    print(json.dumps({
        'fallback_set': True,
        'session_dir': str(session_dir),
        'synced_standby': synced_standby,
        **cfg,
    }, indent=2))
    return 0


def cmd_clear_fallback(args):
    session_dir = resolve_session_dir(args.session_dir, args.base_dir)
    fb_file = session_dir / 'fallback.json'
    removed = fb_file.exists()
    if removed:
        fb_file.unlink()
    (session_dir / '.fallback_cleared').write_text(now_iso() + '\n')

    synced_standby = False
    sb = read_json(session_dir / 'standby.json') or {}
    if sb.get('directory') and Path(sb['directory']).is_dir():
        sb_dir = Path(sb['directory'])
        sb_fb = sb_dir / 'fallback.json'
        if sb_fb.exists():
            sb_fb.unlink()
        (sb_dir / '.fallback_cleared').write_text(now_iso() + '\n')
        synced_standby = True

    print(json.dumps({
        'fallback_cleared': removed,
        'session_dir': str(session_dir),
        'synced_standby': synced_standby,
    }, indent=2))
    return 0


def cmd_cancel_item(args):
    session_dir = resolve_session_dir(args.session_dir, args.base_dir)
    target = session_dir / 'queue' / f'{args.item_id}.json'
    if not target.is_file():
        raise FileNotFoundError(f'Queued item not found (may have already started): {args.item_id}')
    target.unlink()
    print(json.dumps({'cancelled': True, 'item_id': args.item_id, 'session_dir': str(session_dir)}, indent=2))
    return 0


def cmd_drain(args):
    session_dir = resolve_session_dir(args.session_dir, args.base_dir)
    sb = read_json(session_dir / 'standby.json') or {}
    sb_job = sb.get('job_id')
    cancelled_standby = None
    kept_standby = None
    if sb_job:
        if getattr(args, 'keep_standby', False):
            kept_standby = str(sb_job)
        else:
            ok, _err = cancel_slurm_job(sb_job)
            if ok:
                cancelled_standby = str(sb_job)
    drain_file = session_dir / '.drain'
    drain_file.write_text(now_iso() + '\n')
    print(json.dumps({
        'draining': True,
        'session_dir': str(session_dir),
        'sentinel': str(drain_file),
        'cancelled_standby_job_id': cancelled_standby,
        'kept_standby_job_id': kept_standby,
    }, indent=2))
    return 0


def cmd_stop(args):
    session_dir = resolve_session_dir(args.session_dir, args.base_dir)
    sub = read_json(session_dir / 'submission.json', {}) or {}
    job_id = sub.get('job_id')
    if not job_id:
        raise RuntimeError(f'No job_id found in {session_dir / "submission.json"}')

    # Cancel the pending standby FIRST so cancelling the active job does not immediately trigger it.
    sb = read_json(session_dir / 'standby.json') or {}
    sb_job = sb.get('job_id')
    cancelled_standby = None
    kept_standby = None
    if sb_job:
        if getattr(args, 'keep_standby', False):
            kept_standby = str(sb_job)
        else:
            ok, _err = cancel_slurm_job(sb_job)
            if ok:
                cancelled_standby = str(sb_job)

    sp.check_call(['scancel', str(job_id)], timeout=20)
    print(json.dumps({
        'stopped': True,
        'job_id': str(job_id),
        'session_dir': str(session_dir),
        'cancelled_standby_job_id': cancelled_standby,
        'kept_standby_job_id': kept_standby,
    }, indent=2))
    return 0


def cmd_ensure_standby(args):
    session_dir = resolve_session_dir(args.session_dir, args.base_dir)
    res = ensure_standby(session_dir, submit_script=args.submit_script, force=args.force)
    print(json.dumps({'session_dir': str(session_dir), **res}, indent=2))
    return 0 if res.get('action') != 'error' else 1


def cmd_rotate(args):
    old_dir = resolve_session_dir(args.session_dir, args.base_dir)
    old_sub = read_json(old_dir / 'submission.json', {}) or {}
    old_job = old_sub.get('job_id')
    if not old_job:
        raise RuntimeError(f'No job_id recorded in {old_dir / "submission.json"}')

    base_dir = Path(old_sub.get('base_dir') or str(old_dir.parent)).expanduser().resolve()
    spec_changed = any(
        val is not None
        for val in (
            args.gpus, args.model, args.partition, args.node, args.exclude,
            args.cpus, args.mem, args.time_limit, args.days, args.idle_seconds, args.max_quota,
        )
    )

    existing_sb = read_json(old_dir / 'standby.json') or {}
    existing_sb_job = existing_sb.get('job_id')
    existing_sb_dir = Path(existing_sb['directory']) if existing_sb.get('directory') else None
    existing_sb_live = is_slurm_info_live(get_slurm_job_info(existing_sb_job)) if existing_sb_job else False

    if not spec_changed and existing_sb_live is True and existing_sb_dir and existing_sb_dir.is_dir():
        (old_dir / '.drain').write_text(now_iso() + '\n')
        new_dir = existing_sb_dir
        new_job_id = str(existing_sb_job)
        reused_standby = True
        update_current_link(base_dir, new_dir)
    else:
        if existing_sb_job and existing_sb_live is True:
            cancel_slurm_job(existing_sb_job)

        origin = locate_submit_script(old_dir, args.submit_script)
        if origin is None:
            raise FileNotFoundError(
                'Cannot locate submit_gpu_session.py. Pass --submit-script /path/to/submit_gpu_session.py'
            )

        (old_dir / '.drain').write_text(now_iso() + '\n')

        gpus = args.gpus if args.gpus is not None else old_sub.get('gpus', 4)
        model = args.model or old_sub.get('model', 'H100')
        partitions = args.partition or old_sub.get('partitions')
        cpus = args.cpus if args.cpus is not None else old_sub.get('cpus')
        mem = args.mem or old_sub.get('memory')
        time_limit = args.time_limit or old_sub.get('time_limit') or DEFAULT_TIME_LIMIT
        idle_seconds = args.idle_seconds if args.idle_seconds is not None else old_sub.get('idle_seconds', 0)
        max_quota = args.max_quota if args.max_quota is not None else old_sub.get('max_quota', 5)

        cmd = [
            sys.executable, str(origin),
            '--gpus', str(gpus),
            '--model', str(model),
            '--time', str(time_limit),
            '--idle-seconds', str(idle_seconds),
            '--max-quota', str(max_quota),
            '--base-dir', str(base_dir),
            '--after', str(old_job),
            '--force-new',
            '--is-standby',
            '--predecessor-dir', str(old_dir),
        ]
        if args.days is not None:
            cmd.extend(['--days', str(args.days)])
        if old_sub.get('standby_enabled') is False:
            cmd.append('--no-standby')
        if partitions:
            cmd.extend(['--partition', str(partitions)])
        if args.node:
            cmd.extend(['--node', str(args.node)])
        if args.exclude:
            cmd.extend(['--exclude', str(args.exclude)])
        if cpus is not None:
            cmd.extend(['--cpus', str(cpus)])
        if mem:
            cmd.extend(['--mem', str(mem)])

        out = sp.check_output(cmd, text=True, timeout=45)
        new_sub = json.loads(out)
        new_dir = Path(new_sub['directory'])
        new_job_id = str(new_sub['job_id'])
        reused_standby = False
        update_current_link(base_dir, new_dir)
        atomic_write_json(old_dir / 'standby.json', {
            'job_id': new_job_id,
            'directory': str(new_dir),
            'after_job': str(old_job),
            'time_limit': new_sub.get('time_limit') or time_limit,
            'created_at': now_iso(),
        })

    migrated = []
    old_queue = old_dir / 'queue'
    new_queue = new_dir / 'queue'
    new_queue.mkdir(parents=True, exist_ok=True)
    if old_queue.is_dir():
        for qfile in sorted(old_queue.glob('*.json')):
            os.replace(qfile, new_queue / qfile.name)
            migrated.append(qfile.stem)
    old_fb = old_dir / 'fallback.json'
    if old_fb.is_file():
        shutil.copy2(old_fb, new_dir / 'fallback.json')

    print(json.dumps({
        'rotated': True,
        'reused_standby': reused_standby,
        'old_job_id': str(old_job),
        'old_directory': str(old_dir),
        'new_job_id': new_job_id,
        'new_directory': str(new_dir),
        'migrated_queue_items': migrated,
    }, indent=2))
    return 0


def cmd_status(args):
    session_dir = resolve_session_dir(args.session_dir, args.base_dir)
    sub = read_json(session_dir / 'submission.json', {}) or {}
    state = read_json(session_dir / 'state.json', {}) or {}
    fb = read_json(session_dir / 'fallback.json')
    sb = read_json(session_dir / 'standby.json')
    job_id = sub.get('job_id') or state.get('job_id')
    slurm = get_slurm_job_info(job_id)
    sb_slurm = get_slurm_job_info(sb['job_id']) if sb and sb.get('job_id') else None

    queue_items = []
    qdir = session_dir / 'queue'
    if qdir.is_dir():
        for p in sorted(qdir.glob('*.json')):
            spec = read_json(p, {}) or {}
            queue_items.append({
                'item_id': p.stem,
                'name': spec.get('name'),
                'gpus': spec.get('gpus') or spec.get('max_gpus') or 'all',
                'script': spec.get('script'),
                'queued_at': spec.get('queued_at'),
            })

    runs = []
    rdir = session_dir / 'runs'
    if rdir.is_dir():
        for p in sorted(rdir.iterdir()):
            if p.is_dir():
                res = read_json(p / 'result.json')
                if res:
                    runs.append(res)

    warnings = []
    draining = (session_dir / '.drain').exists()
    if draining:
        warnings.append('Session is draining (.drain present).')
    if state.get('state') == 'idle' and not fb:
        idle_min = (state.get('idle_elapsed_sec') or 0) / 60.0
        if idle_min >= 10:
            warnings.append(
                f'GPUs have been idle for {idle_min:.1f} min with no fallback task; '
                f'queue an experiment, configure a useful fallback, or drain/stop to avoid admin termination.'
            )
    standby_enabled = bool(sub.get('standby_enabled', True))
    if standby_enabled and not draining and is_slurm_info_live(slurm) is True:
        if not sb or is_slurm_info_live(sb_slurm) is False:
            warnings.append(
                'No live pending standby job attached; run "gpu_session.py ensure-standby" on the login node.'
            )
    if state.get('standby_warning'):
        warnings.append(state['standby_warning'])
    if state.get('fallback_warning'):
        warnings.append(state['fallback_warning'])

    time_limit = (slurm or {}).get('time_limit') or sub.get('time_limit') or state.get('time_limit') or DEFAULT_TIME_LIMIT
    standby_payload = None
    if sb:
        standby_payload = dict(sb, slurm=sb_slurm)

    payload = {
        'session_dir': str(session_dir),
        'job_id': job_id,
        'slurm': slurm,
        'standby': standby_payload,
        'submission': {
            'gpus': sub.get('gpus'),
            'model': sub.get('model'),
            'partitions': sub.get('partitions'),
            'time_limit': time_limit,
            'standby_enabled': standby_enabled,
            'is_standby': bool(sub.get('is_standby', False)),
            'submitted_at': sub.get('submitted_at'),
        },
        'controller': state,
        'fallback': fb,
        'queued': queue_items,
        'recent_runs': runs[-10:],
        'warnings': warnings,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    active_items = state.get('active_items') or []
    elapsed = (slurm or {}).get('elapsed') or ''
    time_left = (slurm or {}).get('time_left') or ''
    node = (slurm or {}).get('node') or ''
    time_str = f'elapsed={elapsed} limit={time_limit}' + (f' left={time_left}' if time_left else '')
    print(f'Session:    {session_dir}')
    print(f'Job ID:     {job_id}  (Slurm: {(slurm or {}).get("state", "unknown")} {time_str} {node})')
    if sb:
        sb_state = (sb_slurm or {}).get('state', 'unknown')
        sb_reason = (sb_slurm or {}).get('reason', '')
        sb_lim = (sb_slurm or {}).get('time_limit') or sb.get('time_limit') or time_limit
        print(f'Standby:    {sb.get("job_id")}  (Slurm: {sb_state} {sb_reason} limit={sb_lim})  -> {sb.get("directory")}')
    else:
        print(f'Standby:    none (enabled={standby_enabled})')
    print(f'Allocation: {sub.get("gpus")}x {sub.get("model")} on {sub.get("partitions")}  (CUDA_VISIBLE_DEVICES={state.get("cuda_visible_devices", "n/a")})')
    print(f'Controller: {state.get("state", "not started")}  | active={len(active_items)}  | done={state.get("completed_count", 0)} failed={state.get("failed_count", 0)}')
    if active_items:
        print('Active experiments:')
        for a in active_items:
            print(f'  - {a["item_id"]} ({a["name"]}) gpus=[{",".join(a["gpus"])}] pid={a["pid"]}')
    fb_gpus = state.get('fallback_gpus') or []
    fb_mode = 'silent' if state.get('fallback_silent', True) else 'logged'
    print(f'Fallback:   {fb["script"] if fb else "none"} (active={state.get("fallback_active", False)}, gpus=[{",".join(fb_gpus)}], {fb_mode})')
    print(f'Queued ({len(queue_items)}):')
    for q in queue_items:
        print(f'  - {q["item_id"]} [gpus={q["gpus"]}] ({q["script"]})')
    print(f'Recent runs ({len(runs[-5:])} of {len(runs)}):')
    for r in runs[-5:]:
        print(f'  - {r["item_id"]}  [{r.get("status")}] rc={r.get("exit_code")} ({r.get("duration_sec")}s) -> {r.get("log_path")}')
    for w in warnings:
        print(f'WARNING: {w}')
    return 0


def cmd_logs(args):
    session_dir = resolve_session_dir(args.session_dir, args.base_dir)
    if args.controller:
        logs = sorted(session_dir.glob('slurm-*.out'))
        if not logs:
            raise FileNotFoundError(f'No slurm-*.out log found in {session_dir}')
        target = logs[-1]
    elif args.item:
        target = session_dir / 'runs' / args.item / 'output.log'
    else:
        state = read_json(session_dir / 'state.json', {}) or {}
        cur = state.get('current_item')
        if cur:
            target = session_dir / 'runs' / cur / 'output.log'
        else:
            candidates = sorted((session_dir / 'runs').glob('*/output.log'))
            if not candidates:
                logs = sorted(session_dir.glob('slurm-*.out'))
                if not logs:
                    raise FileNotFoundError(f'No logs found in {session_dir}')
                target = logs[-1]
            else:
                target = candidates[-1]

    if not target.is_file():
        raise FileNotFoundError(f'Log file not found: {target}')
    lines = target.read_text(errors='replace').splitlines()
    print(f'=== {target} (last {min(len(lines), args.tail)} of {len(lines)} lines) ===')
    for line in lines[-args.tail:]:
        print(line)
    return 0


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)

    p_run = sub.add_parser('run', help='Run controller loop inside the Slurm allocation')
    p_run.add_argument('session_dir', help='Session directory path')
    p_run.add_argument('--poll-interval', type=float, default=POLL_INTERVAL_SEC)
    p_run.add_argument('--skip-quota-check', action='store_true', help='Skip squeue quota check (for local tests)')
    p_run.add_argument('--skip-standby-chain', action='store_true', help='Skip auto-chaining next standby on takeover')
    p_run.set_defaults(func=cmd_run)

    p_add = sub.add_parser('add', help='Enqueue an experiment script into a live session')
    p_add.add_argument('session_dir', nargs='?', help='Session directory (default: ~/.cache/gpu-runs/current)')
    p_add.add_argument('--script', required=True, help='Path to experiment shell script')
    p_add.add_argument('--cwd', help='Working directory for the script (default: current directory)')
    p_add.add_argument('--name', help='Human-readable label for this queued run')
    p_add.add_argument('--env', action='append', default=[], help='Environment override KEY=VALUE (repeatable)')
    p_add.add_argument('--gpus', type=int, help='Number of GPUs K <= N for this experiment (default: all N)')
    p_add.add_argument('--max-gpus', type=int, help='Alias for --gpus')
    p_add.add_argument('--no-ensure-standby', action='store_true', help='Skip ensuring a pending standby job is queued')
    p_add.add_argument('--base-dir', help='Override base directory when resolving current session')
    p_add.set_defaults(func=cmd_add)

    p_fb = sub.add_parser('set-fallback', help='Register a silent useful fallback script to occupy idle GPUs')
    p_fb.add_argument('session_dir', nargs='?', help='Session directory (default: current)')
    p_fb.add_argument('--script', required=True, help='Path to useful fallback shell script')
    p_fb.add_argument('--cwd', help='Working directory (default: current directory)')
    p_fb.add_argument('--env', action='append', default=[], help='Environment override KEY=VALUE (repeatable)')
    p_fb.add_argument('--min-gpus', type=int, default=1, help='Minimum idle GPUs required to run fallback (default: 1)')
    p_fb.add_argument('--debug-log', action='store_true', help='Write runs/fallback-*.log instead of silencing to /dev/null')
    p_fb.add_argument('--restart-delay', type=int, default=10, help='Seconds before restarting after clean exit')
    p_fb.add_argument('--base-dir', help='Override base directory')
    p_fb.set_defaults(func=cmd_set_fallback)

    p_cfb = sub.add_parser('clear-fallback', help='Remove fallback script configuration')
    p_cfb.add_argument('session_dir', nargs='?', help='Session directory (default: current)')
    p_cfb.add_argument('--base-dir', help='Override base directory')
    p_cfb.set_defaults(func=cmd_clear_fallback)

    p_cancel = sub.add_parser('cancel-item', help='Remove a not-yet-started item from the queue')
    p_cancel.add_argument('item_id', help='Queued item ID to cancel')
    p_cancel.add_argument('--session-dir', help='Session directory (default: current)')
    p_cancel.add_argument('--base-dir', help='Override base directory')
    p_cancel.set_defaults(func=cmd_cancel_item)

    p_drain = sub.add_parser('drain', help='Finish active/queued experiments then exit session cleanly (cancels standby by default)')
    p_drain.add_argument('session_dir', nargs='?', help='Session directory (default: current)')
    p_drain.add_argument('--keep-standby', action='store_true', help='Keep the pending standby job so it takes over after drain')
    p_drain.add_argument('--base-dir', help='Override base directory')
    p_drain.set_defaults(func=cmd_drain)

    p_stop = sub.add_parser('stop', help='Immediately scancel the session Slurm job (cancels standby first by default)')
    p_stop.add_argument('session_dir', nargs='?', help='Session directory (default: current)')
    p_stop.add_argument('--keep-standby', action='store_true', help='Cancel only the active job so the pending standby takes over immediately')
    p_stop.add_argument('--base-dir', help='Override base directory')
    p_stop.set_defaults(func=cmd_stop)

    p_esb = sub.add_parser('ensure-standby', help='Verify or submit a paired pending standby job (afterany:<job_id>)')
    p_esb.add_argument('session_dir', nargs='?', help='Session directory (default: current)')
    p_esb.add_argument('--submit-script', help='Path to submit_gpu_session.py')
    p_esb.add_argument('--force', action='store_true', help='Submit a standby even if session was created with --no-standby')
    p_esb.add_argument('--base-dir', help='Override base directory')
    p_esb.set_defaults(func=cmd_ensure_standby)

    p_rot = sub.add_parser('rotate', help='Drain current session and hand over to existing standby or a fresh replacement via afterany')
    p_rot.add_argument('session_dir', nargs='?', help='Session directory to rotate (default: current)')
    p_rot.add_argument('--gpus', type=int)
    p_rot.add_argument('--model', choices=['H100', 'A100', 'A6000'])
    p_rot.add_argument('--partition')
    p_rot.add_argument('--node')
    p_rot.add_argument('--exclude')
    p_rot.add_argument('--cpus', type=int)
    p_rot.add_argument('--mem')
    p_rot.add_argument('--time', dest='time_limit')
    p_rot.add_argument('--days', type=float)
    p_rot.add_argument('--idle-seconds', type=int)
    p_rot.add_argument('--max-quota', type=int)
    p_rot.add_argument('--submit-script', help='Path to submit_gpu_session.py')
    p_rot.add_argument('--base-dir', help='Override base directory')
    p_rot.set_defaults(func=cmd_rotate)

    p_st = sub.add_parser('status', help='Show live status of a GPU session')
    p_st.add_argument('session_dir', nargs='?', help='Session directory (default: current)')
    p_st.add_argument('--json', action='store_true')
    p_st.add_argument('--base-dir', help='Override base directory')
    p_st.set_defaults(func=cmd_status)

    p_logs = sub.add_parser('logs', help='Tail logs for an item or the session controller')
    p_logs.add_argument('session_dir', nargs='?', help='Session directory (default: current)')
    p_logs.add_argument('--item', help='Specific item ID')
    p_logs.add_argument('--controller', action='store_true', help='Show Slurm controller stdout instead of item log')
    p_logs.add_argument('--tail', type=int, default=50)
    p_logs.add_argument('--base-dir', help='Override base directory')
    p_logs.set_defaults(func=cmd_logs)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
