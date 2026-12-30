#!/usr/bin/env python3
"""Simplified Slurm GPU pool manager and slot-packing controller.

Features: named persistent sessions (~/.cache/gpu-pool/sessions/<name>/),
dynamic K <= N slot packing, continuous afterany standby chaining, non-hardcoded
quota resolution (--max-quota > GPU_QUOTA > config.json > sacctmgr), and a
built-in 1-GPU silent PyTorch fallback preempted selectively per GPU.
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

BASE_DEFAULT = Path(os.environ.get('GPU_POOL_DIR', str(Path.home() / '.cache' / 'gpu-pool')))
DEFAULT_TIME = 'UNLIMITED'
DEFAULT_ROTATE_DAYS = 5.0
DEFAULT_STANDBY_DEPTH = 2
DEFAULT_QUOTA_GRACE_SEC = 60.0
DEFAULT_STANDBY_CHECK_SEC = 1800.0
DEFAULT_ROTATE_RETRY_SEC = 3600.0
NON_COMPETING_REASONS = (
    'Dependency', 'JobHeld', 'BeginTime', 'Held', 'QOS', 'AssocGrp', 'Max', 'ReqNodeNotAvail', 'BadConstraints',
)
MODEL_PARTS = {'H100': 'PH100q,NH100q', 'A100': 'PA100q,NA100q,PA10080q,NA10040q', 'A6000': 'RTXA6Kq'}


def now_iso():
    return datetime.now().isoformat(timespec='seconds')


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return default


def atomic_write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, indent=2) + '\n'
    last_exc = None
    for attempt in range(3):
        tmp = path.parent / f'.{path.name}.{uuid.uuid4().hex[:8]}.tmp'
        try:
            tmp.write_text(payload)
            os.replace(tmp, path)
            return
        except OSError as exc:
            last_exc = exc
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            if attempt < 2:
                time.sleep(0.5 * (attempt + 1))
    raise last_exc


def get_base_dir(arg=None):
    return Path(arg).expanduser().resolve() if arg else BASE_DEFAULT.expanduser().resolve()


def session_path(base_dir, name):
    if not name or not re.fullmatch(r'[A-Za-z0-9._-]{1,64}', name):
        raise ValueError(f'Invalid session name: {name!r}')
    return Path(base_dir) / 'sessions' / name


def parse_gpu_count(text):
    for pat in (r'gres/gpu(?::[^=,\s]+)?=(\d+)', r'gpu(?::[^:,\s]+)?:(\d+)'):
        m = re.search(pat, text or '')
        if m:
            return int(m.group(1))
    return 0


def normalize_time(time_str=None, days=None, default=DEFAULT_TIME):
    if days is not None:
        if float(days) <= 0:
            raise ValueError(f'days must be > 0 (got {days})')
        d, rem = divmod(int(round(float(days) * 86400)), 86400)
        h, rem = divmod(rem, 3600)
        return f'{d}-{h:02d}:{rem // 60:02d}:{rem % 60:02d}'
    if not time_str:
        return default
    raw = str(time_str).strip()
    if m := re.fullmatch(r'(\d+(?:\.\d+)?)d', raw, re.I):
        return normalize_time(days=float(m.group(1)), default=default)
    if m := re.fullmatch(r'(\d+(?:\.\d+)?)h', raw, re.I):
        d, rem = divmod(int(round(float(m.group(1)) * 3600)), 86400)
        h, rem = divmod(rem, 3600)
        return f'{d}-{h:02d}:{rem // 60:02d}:{rem % 60:02d}' if d else f'{h:02d}:{rem // 60:02d}:{rem % 60:02d}'
    return raw


def parse_env(pairs):
    out = {}
    for item in pairs or []:
        if '=' not in item or not item.split('=', 1)[0]:
            raise ValueError(f'Invalid --env (expected KEY=VALUE): {item}')
        k, v = item.split('=', 1)
        out[k] = v
    return out


def slurm_out(cmd, timeout=15):
    if not shutil.which(cmd[0]):
        return None
    try:
        return sp.check_output(cmd, text=True, stderr=sp.DEVNULL, timeout=timeout)
    except (OSError, sp.SubprocessError):
        return None


def detect_slurm_gpu_quota(user):
    limits = []
    for cmd in (
        ['sacctmgr', '-n', '-P', 'show', 'assoc', 'where', f'user={user}', 'format=MaxTRES,GrpTRES'],
        ['sacctmgr', '-n', '-P', 'show', 'qos', 'format=MaxTRESPerUser,MaxTRESPU,GrpTRES'],
    ):
        out = slurm_out(cmd, timeout=10) or ''
        for line in out.splitlines():
            for field in line.split('|'):
                if (n := parse_gpu_count(field)) > 0:
                    limits.append(n)
    return min(limits) if limits else None


def resolve_max_quota(base_dir, explicit=None, user=None):
    """Priority: CLI flag > GPU_QUOTA env > config.json > sacctmgr > unset."""
    if explicit is not None:
        return (int(explicit), 'flag') if int(explicit) > 0 else (None, 'unlimited')
    if raw := os.environ.get('GPU_QUOTA', '').strip():
        return (int(raw), 'env:GPU_QUOTA') if int(raw) > 0 else (None, 'unlimited')
    cfg = read_json(Path(base_dir) / 'config.json') or {}
    if cfg.get('max_gpus') is not None:
        v = int(cfg['max_gpus'])
        return (v, 'config.json') if v > 0 else (None, 'unlimited')
    if (det := detect_slurm_gpu_quota(user or getpass.getuser())) is not None:
        return det, 'sacctmgr'
    return None, 'unset'


def get_job_info(job_id):
    if not job_id:
        return None
    out = slurm_out(['squeue', '-j', str(job_id), '-h', '-o', '%i|%T|%M|%l|%L|%N|%P|%R'])
    if out is None:
        return None
    if not out.strip():
        return {'job_id': str(job_id), 'state': 'NOT_IN_QUEUE'}
    p = out.strip().splitlines()[0].split('|', 7)
    keys = ('job_id', 'state', 'elapsed', 'time_limit', 'time_left', 'node', 'partition', 'reason')
    return dict(zip(keys, p))


def is_live(info):
    return None if info is None else (info.get('state') or '').upper() in ('PENDING', 'RUNNING', 'CONFIGURING')


def running_gpus(user):
    out = slurm_out(['squeue', '-u', user, '-t', 'RUNNING', '-h', '-o', '%i|%b'])
    if out is None:
        return None
    total = 0
    for line in out.splitlines():
        if not line.strip():
            continue
        jid, tres = line.split('|', 1)
        n = parse_gpu_count(tres)
        if n == 0 and (info := slurm_out(['scontrol', 'show', 'job', '-o', jid])):
            fields = dict(re.findall(r'(\w+)=(\S+)', info))
            n = parse_gpu_count(fields.get('AllocTRES')) or parse_gpu_count(fields.get('ReqTRES'))
        total += n
    return total


def check_quota_with_grace(user, max_q, grace_sec=DEFAULT_QUOTA_GRACE_SEC, interval=5.0):
    """Verify running GPUs <= max_q, retrying over grace_sec to avoid false aborts during J1->J2 teardown lag."""
    if max_q is None:
        return True, None
    deadline = time.monotonic() + max(0.0, float(grace_sec))
    last_cur = None
    while True:
        cur = running_gpus(user)
        last_cur = cur
        if cur is None or cur <= max_q:
            return True, cur
        rem = deadline - time.monotonic()
        if rem <= 0:
            return False, last_cur
        time.sleep(min(float(interval), rem))


def node_idle_gpus(node):
    """Return count of currently idle GPUs on a specific Slurm node, or None if unavailable."""
    if not node:
        return None
    out = slurm_out(['scontrol', 'show', 'node', '-o', str(node)])
    if not out:
        return None
    fields = dict(re.findall(r'(\w+)=(\S*)', out))
    cfg = parse_gpu_count(fields.get('CfgTRES') or fields.get('Gres'))
    if cfg <= 0:
        return None
    alloc = parse_gpu_count(fields.get('AllocTRES'))
    return max(0, cfg - alloc)


def find_competing_older_pending(partitions, user, standby_job_id, freeing_gpus=None, node=None):
    """Return other users' eligible PENDING jobs on partitions with JobID < standby_job_id that could fit on release."""
    if not partitions or not standby_job_id or not str(standby_job_id).isdigit():
        return None
    out = slurm_out(['squeue', '-p', str(partitions), '-t', 'PENDING', '-h', '-o', '%i|%u|%R|%b'])
    if out is None:
        return None
    max_fit = None
    if freeing_gpus is not None and int(freeing_gpus) > 0 and node:
        idle = node_idle_gpus(node)
        if idle is not None:
            max_fit = idle + int(freeing_gpus)
    sb_num = int(standby_job_id)
    competing = []
    for line in out.splitlines():
        if not line.strip() or '|' not in line:
            continue
        parts = line.split('|', 3)
        if len(parts) < 3:
            continue
        jid, u, reason = parts[0].strip(), parts[1].strip(), parts[2].strip()
        tres = parts[3].strip() if len(parts) > 3 else ''
        if u == user or not jid.isdigit() or int(jid) >= sb_num:
            continue
        clean_reason = reason.strip('() ')
        if any(clean_reason.startswith(prefix) for prefix in NON_COMPETING_REASONS):
            continue
        req_gpus = parse_gpu_count(tres)
        if max_fit is not None and req_gpus > 0 and req_gpus > max_fit:
            continue
        competing.append({'job_id': jid, 'user': u, 'reason': reason, 'gpus': req_gpus})
    competing.sort(key=lambda r: int(r['job_id']))
    return competing


def cancel_job(job_id):
    if not job_id or not shutil.which('scancel'):
        return False
    return sp.run(['scancel', str(job_id)], stdout=sp.DEVNULL, stderr=sp.DEVNULL, timeout=20).returncode == 0


def cancel_session_jobs(other_dir, for_name):
    """Mark a yielded session draining and cancel its live standbys tail-first before its active job."""
    other_dir = Path(other_dir)
    ojobs = read_json(other_dir / 'jobs.json') or {}
    chain = get_standby_chain(ojobs)
    active = ojobs.get('active_job_id')
    candidates = list(reversed(chain)) + ([str(active)] if active and str(active) not in chain else [])
    live_targets = [jid for jid in candidates if is_live(get_job_info(jid)) is not False]
    if not live_targets:
        return []
    try:
        (other_dir / '.drain').write_text(f'yielded_to:{for_name} {now_iso()}\n')
    except OSError:
        pass
    cancelled = []
    for ojid in live_targets:
        print(f'[{now_iso()}] Yielding session {other_dir.name} job {ojid} for {for_name}', file=sys.stderr)
        if cancel_job(ojid):
            cancelled.append(ojid)
    if chain:
        try:
            with (other_dir / '.jobs.lock').open('a') as olock:
                fcntl.flock(olock, fcntl.LOCK_EX)
                cur_ojobs = read_json(other_dir / 'jobs.json') or {}
                set_standby_chain(cur_ojobs, [])
                cur_ojobs['updated_at'] = now_iso()
                atomic_write_json(other_dir / 'jobs.json', cur_ojobs)
        except OSError:
            pass
    return cancelled


def snapshot_scripts(sdir):
    src_dir = Path(__file__).resolve().parent
    for src, dst in (('gpu_pool.py', 'runner.py'), ('runner.sbatch', 'runner.sbatch'), ('fallback_train.py', 'fallback_train.py')):
        p_src, p_dst = src_dir / src, Path(sdir) / dst
        if p_src.is_file() and (not p_dst.exists() or p_src.resolve() != p_dst.resolve()):
            tmp = Path(sdir) / f'.{dst}.{uuid.uuid4().hex[:8]}.tmp'
            shutil.copy2(p_src, tmp)
            os.replace(tmp, p_dst)


def build_sbatch_cmd(spec, sdir, after_job=None):
    job_name = spec.get('job_name') or 'experiment_runner'
    cmd = [
        'sbatch', '--parsable', '--export=ALL',
        f'--job-name={job_name}', f'--partition={spec["partitions"]}',
        f'--gres=gpu:{spec["gpus"]}', f'--cpus-per-task={spec["cpus"]}',
        f'--mem={spec["memory"]}', f'--time={spec["time_limit"]}',
        f'--output={sdir}/slurm-%j.out', f'--error={sdir}/slurm-%j.err',
    ]
    if spec.get('node'):
        cmd.append(f'--nodelist={spec["node"]}')
    if spec.get('exclude'):
        cmd.append(f'--exclude={spec["exclude"]}')
    if after_job:
        cmd.append(f'--dependency=afterany:{after_job}')
    return cmd + [str(Path(sdir) / 'runner.sbatch')]


def submit_sbatch(spec, sdir, base_dir, after_job=None):
    env = dict(os.environ, SESSION_DIR=str(sdir), GPU_POOL_DIR=str(base_dir), SESSION_GPU_COUNT=str(spec['gpus']))
    cmd = build_sbatch_cmd(spec, sdir, after_job=after_job)
    out = sp.check_output(cmd, env=env, cwd=sdir, text=True, stderr=sp.PIPE, timeout=30)
    return out.strip().split(';')[0], cmd


def get_standby_chain(jobs):
    active_id = str((jobs or {}).get('active_job_id') or '')
    raw = (jobs or {}).get('standby_chain')
    if not isinstance(raw, list):
        sb = (jobs or {}).get('standby_job_id')
        raw = [sb] if sb else []
    out = []
    for jid in raw:
        s = str(jid).strip() if jid else ''
        if s and s != active_id and s not in out:
            out.append(s)
    return out


def set_standby_chain(jobs, chain):
    clean = [str(x) for x in chain if x]
    jobs['standby_chain'] = clean
    jobs['standby_job_id'] = clean[0] if clean else None
    return jobs


def ensure_standby(sdir, base_dir, force=False, depth=None):
    sdir = Path(sdir).resolve()
    with (sdir / '.jobs.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (sdir / '.drain').exists() and not force:
            return {'action': 'skipped', 'reason': 'draining'}
        spec, jobs = read_json(sdir / 'spec.json') or {}, read_json(sdir / 'jobs.json') or {}
        active_id = jobs.get('active_job_id') or os.environ.get('SLURM_JOB_ID')
        if not active_id or (not spec.get('standby_enabled', True) and not force):
            return {'action': 'skipped', 'reason': 'disabled_or_no_active'}
        target_depth = int(depth) if depth is not None else int(spec.get('standby_depth') or 1)
        if force and target_depth < 1:
            target_depth = 1
        if target_depth < 1:
            return {'action': 'skipped', 'reason': 'depth_zero'}

        existing = get_standby_chain(jobs)
        live_chain = []
        for jid in existing:
            live = is_live(get_job_info(jid))
            if live is None:
                return {'action': 'skipped', 'reason': 'slurm_unavailable'}
            if live is True:
                live_chain.append(jid)

        if len(live_chain) >= target_depth:
            if jobs.get('standby_chain') != live_chain or jobs.get('standby_job_id') != live_chain[0]:
                jobs['active_job_id'] = str(active_id)
                set_standby_chain(jobs, live_chain)
                jobs['updated_at'] = now_iso()
                atomic_write_json(sdir / 'jobs.json', jobs)
            return {'action': 'reused', 'job_id': live_chain[0], 'standby_chain': live_chain, 'after_job': str(active_id)}

        if not shutil.which('sbatch'):
            if live_chain != existing:
                jobs['active_job_id'] = str(active_id)
                set_standby_chain(jobs, live_chain)
                jobs['updated_at'] = now_iso()
                atomic_write_json(sdir / 'jobs.json', jobs)
            return {'action': 'skipped', 'reason': 'sbatch_unavailable', 'standby_chain': live_chain}

        created = []
        while len(live_chain) < target_depth:
            after_id = live_chain[-1] if live_chain else str(active_id)
            try:
                new_sb, _ = submit_sbatch(spec, sdir, base_dir, after_job=after_id)
            except (OSError, sp.SubprocessError) as exc:
                if created or live_chain != existing:
                    jobs['active_job_id'] = str(active_id)
                    set_standby_chain(jobs, live_chain)
                    jobs['updated_at'] = now_iso()
                    atomic_write_json(sdir / 'jobs.json', jobs)
                return {
                    'action': 'error',
                    'reason': (getattr(exc, 'stderr', None) or str(exc)).strip(),
                    'standby_chain': live_chain,
                    'created': created,
                }
            live_chain.append(str(new_sb))
            created.append(str(new_sb))

        jobs['active_job_id'] = str(active_id)
        set_standby_chain(jobs, live_chain)
        jobs['updated_at'] = now_iso()
        atomic_write_json(sdir / 'jobs.json', jobs)
        return {
            'action': 'created',
            'job_id': live_chain[0],
            'created': created,
            'standby_chain': live_chain,
            'after_job': str(active_id),
        }


def terminate_pg(proc, grace=15.0):
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.2)
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        proc.wait(timeout=5)
    except (ProcessLookupError, sp.TimeoutExpired):
        pass


def resolve_fallback_cmd(sdir, fb):
    fb = fb if fb is not None else {'mode': 'builtin', 'silent': True}
    if fb.get('disabled') or fb.get('mode') == 'none':
        return None
    silent = bool(fb.get('silent', True))
    if fb.get('mode') == 'script' or fb.get('script'):
        script = fb.get('script', '')
        if not script or not Path(script).is_file():
            return ('MISSING', script, {}, silent)
        return (['bash', script], fb.get('cwd') or str(sdir), fb.get('env') or {}, silent)
    fb_py = Path(sdir) / 'fallback_train.py'
    if not fb_py.is_file():
        fb_py = Path(__file__).resolve().with_name('fallback_train.py')
    if not fb_py.is_file():
        return ('MISSING', str(fb_py), {}, silent)
    cwd = fb.get('cwd') or str(sdir)
    if shutil.which('uv') and (Path(cwd) / 'pyproject.toml').is_file():
        argv = ['uv', 'run', 'python', str(fb_py)]
    else:
        argv = [shutil.which('python3') or sys.executable, str(fb_py)]
    return (argv, cwd, fb.get('env') or {}, silent)


def cmd_run(args):
    sdir, base_dir = Path(args.session_dir).expanduser().resolve(), get_base_dir(args.base_dir)
    (sdir / 'queue').mkdir(parents=True, exist_ok=True)
    (sdir / 'runs').mkdir(parents=True, exist_ok=True)

    run_lock = (sdir / '.run.lock').open('a')
    for _ in range(60):
        try:
            fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            time.sleep(0.5)
    else:
        print(f'[{now_iso()}] ERROR: .run.lock already held in {sdir}', file=sys.stderr)
        return 3

    sig_box = {'sig': None}
    signal.signal(signal.SIGTERM, lambda s, _: sig_box.__setitem__('sig', s))
    signal.signal(signal.SIGINT, lambda s, _: sig_box.__setitem__('sig', s))

    spec = read_json(sdir / 'spec.json') or {}
    user = getpass.getuser()
    job_id = os.environ.get('SLURM_JOB_ID') or (read_json(sdir / 'jobs.json') or {}).get('active_job_id')
    raw_gpus = [x.strip() for x in os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') if x.strip()]
    all_gpus = raw_gpus or [str(i) for i in range(max(1, int(os.environ.get('SESSION_GPU_COUNT', '1'))))]

    max_q, q_src = resolve_max_quota(base_dir, explicit=spec.get('max_quota'), user=user)
    rotate_days = float(spec.get('rotate_after_days') or 0.0)
    rotate_after_sec = rotate_days * 86400.0 if rotate_days > 0 else 0.0
    started_mono = time.monotonic()

    my_name = spec.get('name') or sdir.name
    sess_root = base_dir / 'sessions'

    # 1. Unconditional yield_to: cancel any session that explicitly yields to this session (standbys tail-first, then active).
    if sess_root.is_dir():
        for other_dir in sorted(sess_root.iterdir()):
            if other_dir == sdir or not other_dir.is_dir():
                continue
            ospec = read_json(other_dir / 'spec.json') or {}
            yto = ospec.get('yield_to') or []
            if isinstance(yto, str):
                yto = [yto]
            if my_name in yto:
                cancel_session_jobs(other_dir, my_name)

    # Check quota WITH grace window BEFORE promoting jobs.json so a brief J1->J2 teardown lag never falsely aborts or corrupts state.
    if not args.skip_quota_check and max_q is not None:
        # 2. Quota-based yield: if over quota and another lower-priority session opted into yield_on_quota, cancel it.
        cur_now = running_gpus(user)
        if cur_now is not None and cur_now > max_q and not spec.get('yield_on_quota'):
            if sess_root.is_dir():
                for other_dir in sorted(sess_root.iterdir()):
                    if other_dir == sdir or not other_dir.is_dir():
                        continue
                    ospec = read_json(other_dir / 'spec.json') or {}
                    if not ospec.get('yield_on_quota'):
                        continue
                    cancel_session_jobs(other_dir, my_name)
        ok, cur = check_quota_with_grace(user, max_q, grace_sec=args.quota_grace, interval=min(5.0, max(0.05, args.quota_grace / 6.0)))
        if not ok:
            state = {
                'session': spec.get('name') or sdir.name, 'job_id': str(job_id) if job_id else None,
                'node': os.uname().nodename, 'pid': os.getpid(), 'gpu_ids': all_gpus,
                'max_quota': max_q, 'quota_source': q_src, 'started_at': now_iso(),
                'rotate_after_days': rotate_days, 'state': 'aborted_quota',
                'active_items': [], 'fallback_gpus': [], 'fallback_pids': {}, 'completed': 0, 'failed': 0,
                'warning': f'Quota exceeded ({cur} > {max_q})', 'last_heartbeat': now_iso(),
            }
            atomic_write_json(sdir / 'state.json', state)
            run_lock.close()
            return 2

    # Standby takeover: promote active_job_id, advance standby_chain, and clear stale .drain/.rotate markers.
    with (sdir / '.jobs.lock').open('a') as jlock:
        fcntl.flock(jlock, fcntl.LOCK_EX)
        jobs = read_json(sdir / 'jobs.json') or {}
        if job_id and str(jobs.get('active_job_id')) != str(job_id):
            chain = get_standby_chain(jobs)
            if str(job_id) in chain:
                chain = chain[chain.index(str(job_id)) + 1:]
            jobs['active_job_id'] = str(job_id)
            set_standby_chain(jobs, chain)
            jobs['updated_at'] = now_iso()
            atomic_write_json(sdir / 'jobs.json', jobs)
            (sdir / '.drain').unlink(missing_ok=True)
            (sdir / '.rotate').unlink(missing_ok=True)

    state = {
        'session': spec.get('name') or sdir.name, 'job_id': str(job_id) if job_id else None,
        'node': os.uname().nodename, 'pid': os.getpid(), 'gpu_ids': all_gpus,
        'max_quota': max_q, 'quota_source': q_src, 'started_at': now_iso(),
        'rotate_after_days': rotate_days, 'state': 'starting',
        'active_items': [], 'fallback_gpus': [], 'fallback_pids': {}, 'completed': 0, 'failed': 0, 'warning': None,
    }
    atomic_write_json(sdir / 'state.json', state)

    if spec.get('standby_enabled', True) and not args.skip_standby_chain and not (sdir / '.drain').exists():
        sb = ensure_standby(sdir, base_dir)
        if sb.get('action') == 'error':
            state['warning'] = f'Auto-standby failed: {sb.get("reason")}'

    active, fallbacks, backoff, port_i = {}, {}, {}, 0
    next_sb_check = started_mono + float(args.standby_check_interval)
    rotate_postponed_until = 0.0

    def next_port():
        nonlocal port_i
        port_i += 1
        return 29500 + ((os.getpid() + port_i * 17) % 800)

    def free_gpus():
        used = {g for a in active.values() for g in a['gpus']}
        return [g for g in all_gpus if g not in used]

    def stop_fb(g):
        if w := fallbacks.pop(g, None):
            terminate_pg(w['proc'])

    def finish_item(item, interrupted=False):
        rc = item['proc'].wait()
        try:
            item['log_fh'].close()
        except OSError:
            pass
        st = 'done' if rc == 0 else ('interrupted' if interrupted else 'failed')
        item['rec'].update({'status': st, 'exit_code': rc, 'finished_at': now_iso(),
                            'duration_sec': round(time.time() - item['t0'], 2)})
        try:
            atomic_write_json(item['rdir'] / 'result.json', item['rec'])
        except OSError as exc:
            print(f'[{now_iso()}] WARN: finish_item write failed: {exc}', file=sys.stderr)
        state['completed' if st == 'done' else 'failed'] += 1

    def sync_state(label):
        fb_g = [g for g in all_gpus if g in fallbacks]
        state.update({
            'state': label, 'fallback_gpus': fb_g, 'fallback_pids': {g: fallbacks[g]['proc'].pid for g in fb_g},
            'active_items': [{'item_id': k, 'label': v['rec']['label'], 'gpus': v['gpus'], 'pid': v['proc'].pid}
                             for k, v in active.items()],
            'elapsed_hours': round((time.monotonic() - started_mono) / 3600.0, 2),
            'last_heartbeat': now_iso(),
        })
        try:
            atomic_write_json(sdir / 'state.json', state)
        except OSError as exc:
            print(f'[{now_iso()}] WARN: sync_state transient OSError (continuing): {exc}', file=sys.stderr)

    exit_code = 0
    try:
        while sig_box['sig'] is None:
            try:
                now_mono = time.monotonic()
                for iid in [k for k, v in active.items() if v['proc'].poll() is not None]:
                    finish_item(active.pop(iid))

                draining = (sdir / '.drain').exists()
                manual_rotate = (sdir / '.rotate').exists()
                soft_due = (
                    rotate_after_sec > 0
                    and (now_mono - started_mono) >= rotate_after_sec
                    and now_mono >= rotate_postponed_until
                )
                want_rotate = (manual_rotate or soft_due) and not draining

                # Periodic standby health check so a lost/expired standby is restored early.
                if (
                    spec.get('standby_enabled', True)
                    and not args.skip_standby_chain
                    and not draining
                    and float(args.standby_check_interval) > 0
                    and now_mono >= next_sb_check
                ):
                    sb_chk = ensure_standby(sdir, base_dir)
                    if sb_chk.get('action') == 'error':
                        state['warning'] = f'Auto-standby failed: {sb_chk.get("reason")}'
                    elif sb_chk.get('action') in ('created', 'reused') and (state.get('warning') or '').startswith('Auto-standby failed'):
                        state['warning'] = None
                    next_sb_check = now_mono + float(args.standby_check_interval)

                # FIFO K <= N slot packing: preempt ONLY the K fallback GPUs needed.
                # Stop pulling NEW queue items during rotation so they stay in queue/ for the standby.
                while sig_box['sig'] is None and not want_rotate:
                    qfiles = sorted(p for p in (sdir / 'queue').glob('*.json') if not p.name.startswith('.'))
                    if not qfiles or (qspec := read_json(qfiles[0])) is None:
                        break
                    need = max(1, min(int(qspec.get('gpus') or len(all_gpus)), len(all_gpus)))
                    avail = free_gpus()
                    if len(avail) < need:
                        break
                    gpus = avail[:need]
                    for g in gpus:
                        stop_fb(g)
                    iid, rdir = qfiles[0].stem, sdir / 'runs' / qfiles[0].stem
                    rdir.mkdir(parents=True, exist_ok=True)
                    os.replace(qfiles[0], rdir / 'spec.json')
                    port = next_port()
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(gpus), NUM_GPUS=str(len(gpus)),
                               MASTER_PORT=str(port), GPU_POOL_SESSION_DIR=str(sdir), GPU_POOL_ITEM_ID=iid)
                    env.setdefault('UV_NO_SYNC', '1')
                    env.update({str(k): str(v) for k, v in (qspec.get('env') or {}).items()})
                    lfh = (rdir / 'output.log').open('wb')
                    proc = sp.Popen(['bash', qspec['script']], cwd=qspec['cwd'], env=env,
                                    stdin=sp.DEVNULL, stdout=lfh, stderr=sp.STDOUT, start_new_session=True)
                    rec = {'item_id': iid, 'label': qspec.get('label') or Path(qspec['script']).name,
                           'script': qspec['script'], 'gpus': gpus, 'master_port': port, 'pid': proc.pid,
                           'status': 'running', 'started_at': now_iso(), 'log_path': str(rdir / 'output.log')}
                    atomic_write_json(rdir / 'result.json', rec)
                    active[iid] = {'proc': proc, 'log_fh': lfh, 'gpus': gpus, 't0': time.time(), 'rdir': rdir, 'rec': rec}

                if draining and not active and not list((sdir / 'queue').glob('*.json')):
                    for g in list(fallbacks):
                        stop_fb(g)
                    sync_state('drained')
                    return 0

                # Graceful rotation gate: once active runs finish, confirm standby + queue safety before exiting.
                if want_rotate and not active and now_mono >= rotate_postponed_until:
                    safe_to_rotate = True
                    if not args.skip_standby_chain:
                        sb = ensure_standby(sdir, base_dir, force=True)
                        sb_id = sb.get('job_id') or (read_json(sdir / 'jobs.json') or {}).get('standby_job_id')
                        sb_live = is_live(get_job_info(sb_id)) if sb_id else False
                        if sb_live is not True:
                            safe_to_rotate = False
                            state['warning'] = f'Rotation postponed: no live standby ({sb.get("reason") or sb.get("action")})'
                            rotate_postponed_until = now_mono + float(args.rotate_retry_sec)
                        elif not manual_rotate:
                            comp = find_competing_older_pending(
                                spec.get('partitions'), user, sb_id,
                                freeing_gpus=int(spec.get('gpus') or len(all_gpus)),
                                node=spec.get('node') or os.uname().nodename,
                            )
                            if comp:
                                safe_to_rotate = False
                                top = comp[0]
                                state['warning'] = (
                                    f'Soft-rotation postponed: older pending job {top["job_id"]} '
                                    f'({top["user"]}, {top.get("gpus") or "?"} GPU) ahead of standby {sb_id}'
                                )
                                rotate_postponed_until = now_mono + float(args.rotate_retry_sec)
                    if safe_to_rotate:
                        for g in list(fallbacks):
                            stop_fb(g)
                        (sdir / '.rotate').unlink(missing_ok=True)
                        state['warning'] = None
                        sync_state('rotated')
                        return 0

                # Maintain 1-GPU silent fallback workers on leftover idle GPUs (including during tail-job rotation wait).
                res = None if draining else resolve_fallback_cmd(sdir, read_json(sdir / 'fallback.json'))
                sig = None if (res is None or res[0] == 'MISSING') else (tuple(res[0]), res[1], tuple(sorted(res[2].items())), res[3])
                idle = set(free_gpus())
                for g in list(fallbacks):
                    if (rc := fallbacks[g]['proc'].poll()) is not None:
                        fallbacks.pop(g)
                        bo = backoff.setdefault(g, {'until': 0.0, 'fails': 0})
                        bo['fails'] = 0 if rc == 0 else bo['fails'] + 1
                        bo['until'] = time.monotonic() + (5 if rc == 0 else min(300, 30 * bo['fails']))
                        state['warning'] = None if rc == 0 else f'Fallback GPU {g} exited rc={rc} ({bo["fails"]}x)'
                    elif sig is None or g not in idle or fallbacks[g]['sig'] != sig:
                        stop_fb(g)
                        backoff.pop(g, None)
                if res and res[0] == 'MISSING':
                    state['warning'] = f'Fallback missing: {res[1]}'
                elif sig is not None:
                    argv, fb_cwd, fb_env_extra, silent = res
                    for g in free_gpus():
                        if g in fallbacks or ((bo := backoff.get(g)) and time.monotonic() < bo['until']):
                            continue
                        fenv = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), NUM_GPUS='1', MASTER_PORT=str(next_port()))
                        fenv.setdefault('UV_NO_SYNC', '1')
                        fenv.update({str(k): str(v) for k, v in fb_env_extra.items()})
                        proc = sp.Popen(argv, cwd=fb_cwd, env=fenv, stdin=sp.DEVNULL,
                                        stdout=sp.DEVNULL if silent else None, stderr=sp.STDOUT if silent else None,
                                        start_new_session=True)
                        fallbacks[g] = {'proc': proc, 'sig': sig}

                label = 'rotating' if (want_rotate and active) else ('running' if active else ('fallback' if fallbacks else 'idle'))
                sync_state(label)
            except OSError as exc:
                state['warning'] = f'Transient OSError (retrying): {exc}'
                print(f'[{now_iso()}] WARN: controller loop OSError (continuing): {exc}', file=sys.stderr)
                time.sleep(max(5.0, float(args.poll_interval)))
                continue
            time.sleep(args.poll_interval)
        exit_code = 128 + int(sig_box['sig'])
    finally:
        for g in list(fallbacks):
            stop_fb(g)
        for iid in list(active):
            item = active.pop(iid)
            terminate_pg(item['proc'], grace=20.0)
            finish_item(item, interrupted=True)
        if state.get('state') not in ('drained', 'rotated', 'aborted_quota'):
            sync_state('interrupted' if sig_box['sig'] else 'stopped')
        run_lock.close()
    return exit_code


def cmd_config(args):
    base = get_base_dir(args.base_dir)
    cfg = read_json(base / 'config.json') or {}
    if args.max_gpus is not None:
        cfg.pop('max_gpus', None) if args.max_gpus <= 0 else cfg.__setitem__('max_gpus', int(args.max_gpus))
    if args.default_time:
        cfg['default_time'] = normalize_time(args.default_time)
    if args.rotate_after_days is not None:
        if float(args.rotate_after_days) < 0:
            raise ValueError(f'rotate_after_days must be >= 0 (got {args.rotate_after_days})')
        cfg['rotate_after_days'] = float(args.rotate_after_days)
    if args.standby_depth is not None:
        if int(args.standby_depth) < 1:
            raise ValueError(f'standby_depth must be >= 1 (got {args.standby_depth})')
        cfg['standby_depth'] = int(args.standby_depth)
    if args.max_gpus is not None or args.default_time or args.rotate_after_days is not None or args.standby_depth is not None:
        cfg['updated_at'] = now_iso()
        atomic_write_json(base / 'config.json', cfg)
    q, src = resolve_max_quota(base)
    print(json.dumps({
        'config_path': str(base / 'config.json'), 'config': cfg,
        'effective_max_gpus': q, 'quota_source': src,
        'effective_default_time': cfg.get('default_time') or DEFAULT_TIME,
        'effective_rotate_after_days': cfg.get('rotate_after_days', DEFAULT_ROTATE_DAYS),
        'effective_standby_depth': int(cfg.get('standby_depth') or DEFAULT_STANDBY_DEPTH),
    }, indent=2))
    return 0


def cmd_start(args):
    base, user = get_base_dir(args.base_dir), getpass.getuser()
    sdir = session_path(base, args.name)
    cfg = read_json(base / 'config.json') or {}
    max_q, q_src = resolve_max_quota(base, explicit=args.max_quota, user=user)
    if args.gpus < 1 or (max_q is not None and args.gpus > max_q):
        raise ValueError(f'Requested {args.gpus} GPUs outside quota {max_q} ({q_src})')
    model = args.model or ('custom' if args.partition else 'H100')
    time_limit = normalize_time(args.time_limit, args.days, default=cfg.get('default_time') or DEFAULT_TIME)
    if args.rotate_after_days is not None:
        if float(args.rotate_after_days) < 0:
            raise ValueError(f'rotate_after_days must be >= 0 (got {args.rotate_after_days})')
        rotate_after_days = float(args.rotate_after_days)
    elif args.no_standby or str(time_limit).upper() != 'UNLIMITED':
        rotate_after_days = 0.0
    else:
        rotate_after_days = float(cfg.get('rotate_after_days', DEFAULT_ROTATE_DAYS))
    if args.no_standby:
        standby_depth = 0
    elif args.standby_depth is not None:
        if int(args.standby_depth) < 1:
            raise ValueError(f'standby_depth must be >= 1 (got {args.standby_depth})')
        standby_depth = int(args.standby_depth)
    else:
        standby_depth = int(cfg.get('standby_depth') or DEFAULT_STANDBY_DEPTH)
    spec = {
        'name': args.name, 'job_name': args.job_name, 'gpus': args.gpus, 'model': model,
        'partitions': args.partition or MODEL_PARTS[model], 'node': args.node, 'exclude': args.exclude,
        'cpus': args.cpus or max(4, 4 * args.gpus), 'memory': args.mem or f'{min(128, 32 * args.gpus)}G',
        'time_limit': time_limit, 'rotate_after_days': rotate_after_days,
        'standby_enabled': not args.no_standby, 'standby_depth': standby_depth,
        'max_quota': args.max_quota, 'updated_at': now_iso(),
    }
    cwd = str(Path(args.cwd).expanduser().resolve()) if args.cwd else str(Path.cwd().resolve())
    if args.no_fallback:
        fb = {'disabled': True, 'mode': 'none'}
    elif args.fallback_script:
        p = Path(args.fallback_script).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f'Fallback script not found: {p}')
        fb = {'mode': 'script', 'script': str(p), 'cwd': cwd, 'env': {}, 'silent': True}
    else:
        fb = {'mode': 'builtin', 'cwd': cwd, 'env': {}, 'silent': True}

    if args.dry_run:
        print(json.dumps({'session_dir': str(sdir), 'spec': spec, 'fallback': fb,
                          'effective_max_gpus': max_q, 'quota_source': q_src,
                          'sbatch_cmd': build_sbatch_cmd(spec, sdir)}, indent=2))
        return 0
    if not shutil.which('sbatch') or not shutil.which('squeue'):
        raise RuntimeError('Slurm (sbatch/squeue) not found. Load slurm module first.')

    (sdir / 'queue').mkdir(parents=True, exist_ok=True)
    (sdir / 'runs').mkdir(exist_ok=True)
    jobs = read_json(sdir / 'jobs.json') or {}
    if not args.force and is_live(get_job_info(jobs.get('active_job_id'))) is True:
        sb = ensure_standby(sdir, base) if spec['standby_enabled'] else None
        print(json.dumps({'reused': True, 'name': args.name, 'active_job_id': jobs['active_job_id'], 'standby': sb}, indent=2))
        return 0
    if max_q is None:
        print('NOTE: No GPU quota configured; set via: gpu_pool.py config --max-gpus <N>', file=sys.stderr)
    elif (running_gpus(user) or 0) + args.gpus > max_q:
        print(f'WARNING: running GPUs + {args.gpus} exceeds quota {max_q} ({q_src})', file=sys.stderr)

    (sdir / '.drain').unlink(missing_ok=True)
    (sdir / '.rotate').unlink(missing_ok=True)
    snapshot_scripts(sdir)
    atomic_write_json(sdir / 'spec.json', spec)
    atomic_write_json(sdir / 'fallback.json', fb)
    active_id, cmd = submit_sbatch(spec, sdir, base, after_job=args.after)
    atomic_write_json(sdir / 'jobs.json', {'active_job_id': str(active_id), 'standby_job_id': None, 'standby_chain': [], 'updated_at': now_iso()})
    sb = ensure_standby(sdir, base) if spec['standby_enabled'] else None
    print(json.dumps({'started': True, 'name': args.name, 'active_job_id': str(active_id), 'standby': sb, 'command': cmd}, indent=2))
    return 0


def cmd_chain(args):
    """Top up an existing session's standby chain to target depth and stage updated controller scripts for upcoming standbys."""
    base = get_base_dir(args.base_dir)
    sdir = session_path(base, args.name)
    spec = read_json(sdir / 'spec.json')
    if not spec:
        raise FileNotFoundError(f'Session {args.name!r} not found')
    cfg = read_json(base / 'config.json') or {}
    target_depth = int(args.depth) if args.depth is not None else int(spec.get('standby_depth') or cfg.get('standby_depth') or DEFAULT_STANDBY_DEPTH)
    if target_depth < 1:
        raise ValueError(f'depth must be >= 1 (got {target_depth})')
    spec['standby_enabled'] = True
    spec['standby_depth'] = target_depth
    spec['updated_at'] = now_iso()
    atomic_write_json(sdir / 'spec.json', spec)
    snapshot_scripts(sdir)
    sb = ensure_standby(sdir, base, force=True, depth=target_depth)
    print(json.dumps({'session': args.name, 'standby_depth': target_depth, 'standby': sb}, indent=2))
    return 0


def cmd_add(args):
    base = get_base_dir(args.base_dir)
    sdir = session_path(base, args.name)
    spec = read_json(sdir / 'spec.json')
    if not spec:
        raise FileNotFoundError(f'Session {args.name!r} not found; run "start" first.')
    script = Path(args.script).expanduser().resolve()
    cwd = Path(args.cwd).expanduser().resolve() if args.cwd else Path.cwd().resolve()
    if not script.is_file() or not cwd.is_dir():
        raise FileNotFoundError(f'Invalid script or cwd: {script} / {cwd}')
    if args.gpus is not None and not (1 <= args.gpus <= int(spec['gpus'])):
        raise ValueError(f'--gpus must be in 1..{spec["gpus"]}')
    safe = re.sub(r'[^A-Za-z0-9._-]+', '_', args.label or script.stem).strip('_')[:40]
    iid = f'{int(time.time() * 1000)}-{safe}-{uuid.uuid4().hex[:6]}'
    atomic_write_json(sdir / 'queue' / f'{iid}.json', {
        'item_id': iid, 'label': args.label or script.stem, 'script': str(script),
        'cwd': str(cwd), 'gpus': args.gpus, 'env': parse_env(args.env), 'queued_at': now_iso(),
    })
    sb = None if args.no_ensure_standby else ensure_standby(sdir, base)
    print(json.dumps({'queued': True, 'session': args.name, 'item_id': iid, 'gpus': args.gpus or spec['gpus'],
                      'log_path': str(sdir / 'runs' / iid / 'output.log'), 'standby': sb}, indent=2))
    return 0


def cmd_fallback(args):
    sdir = session_path(get_base_dir(args.base_dir), args.name)
    if not sdir.is_dir():
        raise FileNotFoundError(f'Session {args.name!r} not found')
    cwd = str(Path(args.cwd).expanduser().resolve()) if args.cwd else str(Path.cwd().resolve())
    if args.clear:
        cfg = {'disabled': True, 'mode': 'none'}
    elif args.script:
        p = Path(args.script).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(p)
        cfg = {'mode': 'script', 'script': str(p), 'cwd': cwd, 'env': parse_env(args.env), 'silent': True}
    else:
        cfg = {'mode': 'builtin', 'cwd': cwd, 'env': parse_env(args.env), 'silent': True}
    atomic_write_json(sdir / 'fallback.json', cfg)
    print(json.dumps({'session': args.name, 'fallback': cfg}, indent=2))
    return 0


def cmd_stop(args):
    base = get_base_dir(args.base_dir)
    sdir = session_path(base, args.name)
    spec, jobs = read_json(sdir / 'spec.json') or {}, read_json(sdir / 'jobs.json') or {}
    if not spec:
        raise FileNotFoundError(f'Session {args.name!r} not found')
    active_id = jobs.get('active_job_id')
    chain = get_standby_chain(jobs)
    if args.rotate:
        changed = False
        for k, v in (('gpus', args.gpus), ('partitions', args.partition), ('node', args.node),
                     ('exclude', args.exclude), ('cpus', args.cpus), ('memory', args.mem)):
            if v is not None:
                spec[k], changed = v, True
        if args.time_limit or args.days is not None:
            spec['time_limit'], changed = normalize_time(args.time_limit, args.days), True
        if args.rotate_after_days is not None:
            if float(args.rotate_after_days) < 0:
                raise ValueError(f'rotate_after_days must be >= 0 (got {args.rotate_after_days})')
            spec['rotate_after_days'], changed = float(args.rotate_after_days), True
        elif str(spec.get('time_limit') or '').upper() == 'UNLIMITED' and 'rotate_after_days' not in spec:
            cfg = read_json(base / 'config.json') or {}
            spec['rotate_after_days'] = float(cfg.get('rotate_after_days', DEFAULT_ROTATE_DAYS))
            changed = True
        if args.standby_depth is not None:
            if int(args.standby_depth) < 1:
                raise ValueError(f'standby_depth must be >= 1 (got {args.standby_depth})')
            spec['standby_depth'] = int(args.standby_depth)
            atomic_write_json(sdir / 'spec.json', spec)
        if changed:
            atomic_write_json(sdir / 'spec.json', spec)
            if chain:
                for jid in reversed(chain):
                    cancel_job(jid)
                set_standby_chain(jobs, [])
                atomic_write_json(sdir / 'jobs.json', jobs)
        # Check whether the currently running runner.py supports .rotate before snapshotting the updated runner.py for standby.
        old_runner = sdir / 'runner.py'
        supports_rotate_marker = old_runner.is_file() and ('.rotate' in old_runner.read_text(errors='ignore'))
        snapshot_scripts(sdir)
        sb = ensure_standby(sdir, base, force=True)
        sb_id_final = sb.get('job_id') or (read_json(sdir / 'jobs.json') or {}).get('standby_job_id')
        node_for_check = spec.get('node') or (get_job_info(active_id) or {}).get('node')
        competing = find_competing_older_pending(
            spec.get('partitions'), getpass.getuser(), sb_id_final,
            freeing_gpus=int(spec.get('gpus') or 0), node=node_for_check,
        )
        marker = '.rotate' if supports_rotate_marker else '.drain'
        (sdir / marker).write_text(now_iso() + '\n')
        out = {'rotated': True, 'session': args.name, 'marker': marker, 'standby': sb}
        if competing:
            out['warning_competing_older_pending'] = competing
        print(json.dumps(out, indent=2))
        return 0
    cancelled_sbs = []
    if chain and not args.keep_standby:
        for jid in reversed(chain):
            if cancel_job(jid):
                cancelled_sbs.append(jid)
        if cancelled_sbs:
            set_standby_chain(jobs, [j for j in chain if j not in cancelled_sbs])
            atomic_write_json(sdir / 'jobs.json', jobs)
    cancelled_sb = cancelled_sbs[-1] if len(cancelled_sbs) == 1 else (cancelled_sbs or None)
    if args.drain:
        (sdir / '.drain').write_text(now_iso() + '\n')
        print(json.dumps({'draining': True, 'session': args.name, 'cancelled_standby': cancelled_sb}, indent=2))
        return 0
    if not active_id or not cancel_job(active_id):
        raise RuntimeError(f'Failed to cancel active job {active_id}')
    print(json.dumps({'stopped': True, 'session': args.name, 'cancelled_active': active_id, 'cancelled_standby': cancelled_sb}, indent=2))
    return 0


def cmd_status(args):
    base, user = get_base_dir(args.base_dir), getpass.getuser()
    max_q, q_src = resolve_max_quota(base, user=user)
    cur_gpus = running_gpus(user)
    root = base / 'sessions'
    sdirs = [session_path(base, args.name)] if args.name else (sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else [])
    rows = []
    for d in sdirs:
        if not d.is_dir():
            raise FileNotFoundError(f'Session not found: {d}')
        sp_, jb, st = read_json(d / 'spec.json') or {}, read_json(d / 'jobs.json') or {}, read_json(d / 'state.json') or {}
        chain = get_standby_chain(jb)
        chain_slurm = [get_job_info(jid) for jid in chain]
        rows.append({
            'name': sp_.get('name') or d.name, 'spec': sp_, 'controller': st,
            'draining': (d / '.drain').exists(), 'rotating': (d / '.rotate').exists(),
            'active_job_id': jb.get('active_job_id'), 'active_slurm': get_job_info(jb.get('active_job_id')),
            'standby_job_id': chain[0] if chain else None,
            'standby_slurm': chain_slurm[0] if chain_slurm else None,
            'standby_chain': chain,
            'standby_chain_slurm': chain_slurm,
            'queued': [read_json(p) or {'item_id': p.stem} for p in sorted((d / 'queue').glob('*.json'))],
        })
    if args.json:
        print(json.dumps({'running_gpus': cur_gpus, 'max_gpus': max_q, 'quota_source': q_src, 'sessions': rows}, indent=2))
        return 0
    print(f'GPU Quota: {cur_gpus if cur_gpus is not None else "n/a"} RUNNING / {f"{max_q} ({q_src})" if max_q else "unset"}')
    for r in rows:
        asl, st, sp_ = r['active_slurm'] or {}, r['controller'], r['spec']
        rd = sp_.get('rotate_after_days')
        rot_tag = f' soft_rotate={rd:g}d' if rd else ''
        chain_parts = []
        for jid, info in zip(r['standby_chain'], r['standby_chain_slurm']):
            info = info or {}
            chain_parts.append(f'{jid} ({info.get("state", "none")} {info.get("reason", "")})'.rstrip())
        sb_str = ' -> '.join(chain_parts) if chain_parts else 'none'
        print(f'\n[{r["name"]}] {sp_.get("gpus")}x {sp_.get("model")} ({sp_.get("partitions")}){rot_tag}')
        print(f'  Active:  {r["active_job_id"]} ({asl.get("state", "none")} elapsed={asl.get("elapsed", "-")} left={asl.get("time_left", "-")} node={asl.get("node", "-")})')
        print(f'  Standby: {sb_str}')
        print(f'  State:   {st.get("state", "not started")} | active={len(st.get("active_items") or [])} | fb_gpus={st.get("fallback_gpus", [])} | queued={len(r["queued"])}')
        if st.get('warning'):
            print(f'  WARNING: {st["warning"]}')
    return 0


def cmd_logs(args):
    sdir = session_path(get_base_dir(args.base_dir), args.name)
    if args.controller:
        cands = sorted(sdir.glob('slurm-*.out'))
        target = cands[-1] if cands else None
    elif args.item:
        target = sdir / 'runs' / args.item / 'output.log'
    else:
        items = (read_json(sdir / 'state.json') or {}).get('active_items') or []
        cands = sorted((sdir / 'runs').glob('*/output.log')) or sorted(sdir.glob('slurm-*.out'))
        target = (sdir / 'runs' / items[0]['item_id'] / 'output.log') if items else (cands[-1] if cands else None)
    if not target or not Path(target).is_file():
        raise FileNotFoundError(f'No log found in {sdir}')
    lines = Path(target).read_text(errors='replace').splitlines()
    print(f'=== {target} (last {min(len(lines), args.tail)} of {len(lines)}) ===')
    print('\n'.join(lines[-args.tail:]))
    return 0


def cmd_cancel_item(args):
    p = session_path(get_base_dir(args.base_dir), args.name) / 'queue' / f'{args.item_id}.json'
    if not p.is_file():
        raise FileNotFoundError(f'Queued item not found: {args.item_id}')
    p.unlink()
    print(json.dumps({'cancelled': True, 'session': args.name, 'item_id': args.item_id}, indent=2))
    return 0


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-dir', help='Override root dir (default: ~/.cache/gpu-pool)')
    sub = p.add_subparsers(dest='command', required=True)

    c = sub.add_parser('config', help='View/set user quota & defaults')
    c.add_argument('--max-gpus', type=int)
    c.add_argument('--default-time')
    c.add_argument('--rotate-after-days', type=float, help='Soft graceful rotation interval in days (default: 5; 0 disables)')
    c.add_argument('--standby-depth', type=int, help='Number of chained pending standbys to maintain (default: 2)')
    c.set_defaults(func=cmd_config)

    s = sub.add_parser('start', help='Start or reuse a named GPU session')
    s.add_argument('--name', default='default')
    s.add_argument('--job-name', default='experiment_runner', help='Slurm --job-name (default: experiment_runner)')
    s.add_argument('--gpus', type=int, default=4)
    s.add_argument('--model', choices=sorted(MODEL_PARTS))
    s.add_argument('--partition')
    s.add_argument('--node')
    s.add_argument('--exclude')
    s.add_argument('--cpus', type=int)
    s.add_argument('--mem')
    s.add_argument('--time', dest='time_limit')
    s.add_argument('--days', type=float)
    s.add_argument('--rotate-after-days', type=float, help='Soft graceful rotation interval in days (default: 5 for UNLIMITED, 0 for finite --time)')
    s.add_argument('--standby-depth', type=int, help='Number of chained pending standbys to maintain (default: 2)')
    s.add_argument('--max-quota', type=int)
    s.add_argument('--fallback-script')
    s.add_argument('--no-fallback', action='store_true')
    s.add_argument('--no-standby', action='store_true')
    s.add_argument('--after')
    s.add_argument('--cwd')
    s.add_argument('--force', action='store_true')
    s.add_argument('--dry-run', action='store_true')
    s.set_defaults(func=cmd_start)

    ch = sub.add_parser('chain', help='Top up standby chain depth and stage updated scripts for an existing session')
    ch.add_argument('name', nargs='?', default='default')
    ch.add_argument('--depth', type=int, help='Target chained standby depth (default: session/config depth or 2)')
    ch.set_defaults(func=cmd_chain)

    a = sub.add_parser('add', help='Enqueue a K-GPU experiment script')
    a.add_argument('--name', default='default')
    a.add_argument('--script', required=True)
    a.add_argument('--cwd')
    a.add_argument('--gpus', type=int)
    a.add_argument('--label')
    a.add_argument('--env', action='append', default=[])
    a.add_argument('--no-ensure-standby', action='store_true')
    a.set_defaults(func=cmd_add)

    ci = sub.add_parser('cancel-item', help='Unqueue an unstarted item')
    ci.add_argument('item_id')
    ci.add_argument('--name', default='default')
    ci.set_defaults(func=cmd_cancel_item)

    fb = sub.add_parser('fallback', help='Set built-in, custom script, or --clear fallback')
    fb.add_argument('name', nargs='?', default='default')
    fb.add_argument('--script')
    fb.add_argument('--cwd')
    fb.add_argument('--env', action='append', default=[])
    fb.add_argument('--clear', action='store_true')
    fb.set_defaults(func=cmd_fallback)

    st = sub.add_parser('stop', help='Stop, --drain, or --rotate a session')
    st.add_argument('name', nargs='?', default='default')
    st.add_argument('--drain', action='store_true')
    st.add_argument('--rotate', action='store_true')
    st.add_argument('--keep-standby', action='store_true')
    for flag, kw in (('--gpus', {'type': int}), ('--partition', {}), ('--node', {}), ('--exclude', {}),
                     ('--cpus', {'type': int}), ('--mem', {}), ('--time', {'dest': 'time_limit'}),
                     ('--days', {'type': float}), ('--rotate-after-days', {'type': float}),
                     ('--standby-depth', {'type': int})):
        st.add_argument(flag, **kw)
    st.set_defaults(func=cmd_stop)

    q = sub.add_parser('status', help='Show all sessions (or one) and GPU quota')
    q.add_argument('name', nargs='?')
    q.add_argument('--json', action='store_true')
    q.set_defaults(func=cmd_status)

    lg = sub.add_parser('logs', help='Tail active/latest item or controller log')
    lg.add_argument('name', nargs='?', default='default')
    lg.add_argument('--item')
    lg.add_argument('--controller', action='store_true')
    lg.add_argument('--tail', type=int, default=50)
    lg.set_defaults(func=cmd_logs)

    r = sub.add_parser('run', help='Internal controller loop')
    r.add_argument('session_dir')
    r.add_argument('--poll-interval', type=float, default=2.0)
    r.add_argument('--quota-grace', type=float, default=DEFAULT_QUOTA_GRACE_SEC)
    r.add_argument('--standby-check-interval', type=float, default=DEFAULT_STANDBY_CHECK_SEC)
    r.add_argument('--rotate-retry-sec', type=float, default=DEFAULT_ROTATE_RETRY_SEC)
    r.add_argument('--skip-quota-check', action='store_true')
    r.add_argument('--skip-standby-chain', action='store_true')
    r.set_defaults(func=cmd_run)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
