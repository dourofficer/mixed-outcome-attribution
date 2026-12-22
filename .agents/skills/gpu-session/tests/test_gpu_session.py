"""Unit tests for the gpu-session skill scripts (fast, CPU-only, no Slurm required)."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import threading
import time

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / 'scripts'


def _load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


submit_mod = _load_module('submit_gpu_session', 'submit_gpu_session.py')
session_mod = _load_module('gpu_session', 'gpu_session.py')


class _Args:
    def __init__(self, **kw):
        defaults = dict(
            gpus=4,
            model=None,
            partition=None,
            node=None,
            cpus=None,
            mem=None,
            idle_seconds=0,
            max_quota=5,
            after=None,
        )
        defaults.update(kw)
        for k, v in defaults.items():
            setattr(self, k, v)


def test_plan_defaults_and_partitions():
    cfg = submit_mod.plan(_Args(gpus=4, model='H100'))
    assert cfg['partitions'] == 'PH100q,NH100q'
    assert cfg['cpus'] == 16
    assert cfg['memory'] == '128G'

    cfg_a100 = submit_mod.plan(_Args(gpus=4, model='A100'))
    assert cfg_a100['partitions'] == 'PA100q,NA100q,PA10080q,NA10040q'

    cfg_node = submit_mod.plan(_Args(gpus=2, node='node13'))
    assert cfg_node['model'] == 'A100'
    assert cfg_node['partitions'] == 'NA10040q'
    assert cfg_node['cpus'] == 8
    assert cfg_node['memory'] == '64G'


def test_plan_validation_rejects_over_quota_and_mismatch():
    with pytest.raises(ValueError):
        submit_mod.plan(_Args(gpus=6, max_quota=5))
    with pytest.raises(ValueError):
        submit_mod.plan(_Args(gpus=0))
    with pytest.raises(ValueError):
        submit_mod.plan(_Args(gpus=2, model='H100', node='node01'))


def test_parse_gpu_count_formats():
    assert submit_mod.parse_gpu_count('cpu=16,mem=128G,gres/gpu=4') == 4
    assert submit_mod.parse_gpu_count('gres/gpu:h100=2') == 2
    assert submit_mod.parse_gpu_count('gres/gpu:4') == 4
    assert submit_mod.parse_gpu_count('gpu:3') == 3
    assert submit_mod.parse_gpu_count('(null)') == 0
    assert submit_mod.parse_gpu_count('N/A') == 0


def test_find_reusable_session_handles_null_alloctres(monkeypatch, tmp_path):
    cfg = submit_mod.plan(_Args(gpus=4, model='A100'))
    work_dir = tmp_path / 'run-1'
    work_dir.mkdir()

    def fake_check_output(cmd, **kwargs):
        if cmd[0] == 'squeue':
            return '99999|PENDING|gres/gpu:4|experiment_runner|PA100q,NA100q,PA10080q,NA10040q\n'
        return (
            f'JobId=99999 JobName=experiment_runner AllocTRES=(null) '
            f'ReqTRES=cpu=16,mem=128G,gres/gpu=4 NodeList=(null) ReqNodeList=(null) WorkDir={work_dir}'
        )

    monkeypatch.setattr(submit_mod.sp, 'check_output', fake_check_output)
    reused = submit_mod.find_reusable_session('thanhdo', cfg)
    assert reused == {
        'reused': True,
        'job_id': '99999',
        'state': 'PENDING',
        'directory': str(work_dir),
    }


def test_build_sbatch_command_with_after_dependency(tmp_path):
    cfg = submit_mod.plan(_Args(gpus=4, model='H100', after='123456'))
    cmd = submit_mod.build_sbatch_command(cfg, tmp_path)
    assert '--partition=PH100q,NH100q' in cmd
    assert '--gres=gpu:4' in cmd
    assert '--dependency=afterany:123456' in cmd
    assert cmd[-1] == str(tmp_path / 'experiment_runner.sbatch')


def test_controller_fifo_failure_isolation_max_gpus_and_drain(tmp_path, monkeypatch):
    session_dir = tmp_path / 'session'
    (session_dir / 'queue').mkdir(parents=True)
    (session_dir / 'runs').mkdir(parents=True)
    marker = tmp_path / 'order.log'

    # Script 1: succeeds and logs CUDA_VISIBLE_DEVICES + custom env
    s1 = tmp_path / 's1.sh'
    s1.write_text(
        f'#!/bin/bash\n'
        f'echo "s1 gpus=$CUDA_VISIBLE_DEVICES tag=$TEST_TAG" >> "{marker}"\n'
    )
    # Script 2: fails intentionally (controller must survive and run Script 3)
    s2 = tmp_path / 's2.sh'
    s2.write_text(
        f'#!/bin/bash\n'
        f'echo "s2 fail" >> "{marker}"\n'
        f'exit 7\n'
    )
    # Script 3: succeeds with max_gpus=2 slicing
    s3 = tmp_path / 's3.sh'
    s3.write_text(
        f'#!/bin/bash\n'
        f'echo "s3 gpus=$CUDA_VISIBLE_DEVICES" >> "{marker}"\n'
    )

    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0,1,2,3')
    monkeypatch.setenv('SESSION_IDLE_SECONDS', '0')
    monkeypatch.setenv('SESSION_GPU_COUNT', '4')
    monkeypatch.setenv('SESSION_GPU_MODEL', 'A100')

    # Queue all three items in FIFO order.
    session_mod.main(['add', str(session_dir), '--script', str(s1), '--cwd', str(tmp_path), '--name', 'first', '--env', 'TEST_TAG=alpha'])
    time.sleep(0.02)
    session_mod.main(['add', str(session_dir), '--script', str(s2), '--cwd', str(tmp_path), '--name', 'second'])
    time.sleep(0.02)
    session_mod.main(['add', str(session_dir), '--script', str(s3), '--cwd', str(tmp_path), '--name', 'third', '--max-gpus', '2'])

    # Mark drain right away: controller must finish all 3 queued items before draining!
    session_mod.main(['drain', str(session_dir)])

    rc = session_mod.main(['run', str(session_dir), '--poll-interval', '0.05', '--skip-quota-check'])
    assert rc == 0

    lines = marker.read_text().splitlines()
    assert lines == [
        's1 gpus=0,1,2,3 tag=alpha',
        's2 fail',
        's3 gpus=0,1',
    ]
    state = json.loads((session_dir / 'state.json').read_text())
    assert state['state'] == 'drained'
    assert state['completed_count'] == 2
    assert state['failed_count'] == 1


def test_fallback_runs_when_idle_and_preempts_on_new_item(tmp_path, monkeypatch):
    session_dir = tmp_path / 'session'
    (session_dir / 'queue').mkdir(parents=True)
    (session_dir / 'runs').mkdir(parents=True)
    fb_started = tmp_path / 'fb_started'
    fb_stopped = tmp_path / 'fb_stopped'
    main_ran = tmp_path / 'main_ran'

    fb_script = tmp_path / 'fallback.sh'
    fb_script.write_text(
        f'#!/bin/bash\n'
        f'trap \'touch "{fb_stopped}"; exit 0\' TERM\n'
        f'touch "{fb_started}"\n'
        f'while true; do sleep 0.1; done\n'
    )
    main_script = tmp_path / 'main.sh'
    main_script.write_text(f'#!/bin/bash\necho ok > "{main_ran}"\n')

    session_mod.main(['set-fallback', str(session_dir), '--script', str(fb_script), '--cwd', str(tmp_path)])

    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0,1,2,3')
    monkeypatch.setenv('SESSION_IDLE_SECONDS', '0')

    proc = sp.Popen(
        [sys.executable, str(SCRIPTS_DIR / 'gpu_session.py'), 'run', str(session_dir),
         '--poll-interval', '0.1', '--skip-quota-check'],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES='0,1,2,3', SESSION_IDLE_SECONDS='0'),
    )
    try:
        # Wait for fallback to start.
        deadline = time.monotonic() + 5.0
        while not fb_started.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert fb_started.exists(), 'Fallback did not start when queue was empty'

        # Enqueue a main experiment + drain: fallback must be preempted cleanly, main runs, then session drains.
        session_mod.main(['add', str(session_dir), '--script', str(main_script), '--cwd', str(tmp_path), '--name', 'real'])
        session_mod.main(['drain', str(session_dir)])
        rc = proc.wait(timeout=15)
        assert rc == 0
        assert fb_stopped.exists(), 'Fallback did not receive clean SIGTERM on preemption'
        assert main_ran.read_text().strip() == 'ok'
        # Default fallback is silent: zero fallback-*.log files created.
        assert list((session_dir / 'runs').glob('fallback-*.log')) == []
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5)


def test_gpu_slot_packing_per_gpu_duplicate_fallbacks(tmp_path):
    """On N=4 GPUs: 4 independent 1-GPU silent fallback workers run on GPUs 0,1,2,3.
    - Queue K=2 main job j1 -> ONLY fallback workers on 0,1 are preempted; workers on 2,3 keep their exact PIDs!
    - Queue K=2 main job j2 -> workers on 2,3 are preempted; j1 and j2 run in parallel on 0,1 and 2,3!
    - j1 finishes -> fresh 1-GPU fallback workers spawn on 0,1 while j2 keeps running on 2,3!
    - j2 finishes -> fresh 1-GPU fallback workers spawn on 2,3 so all 4 GPUs are covered!
    - Drain -> exits cleanly with zero fallback log files."""
    session_dir = tmp_path / 'session'
    (session_dir / 'queue').mkdir(parents=True)
    (session_dir / 'runs').mkdir(parents=True)

    job_events = tmp_path / 'job_events.log'
    release_j1 = tmp_path / 'release_j1'
    release_j2 = tmp_path / 'release_j2'

    fb_script = tmp_path / 'fallback.sh'
    fb_script.write_text(
        '#!/bin/bash\n'
        'trap \'exit 0\' TERM\n'
        'while true; do sleep 0.05; done\n'
    )
    j1_script = tmp_path / 'j1.sh'
    j1_script.write_text(
        f'#!/bin/bash\n'
        f'echo "j1:$CUDA_VISIBLE_DEVICES" >> "{job_events}"\n'
        f'while [ ! -f "{release_j1}" ]; do sleep 0.05; done\n'
    )
    j2_script = tmp_path / 'j2.sh'
    j2_script.write_text(
        f'#!/bin/bash\n'
        f'echo "j2:$CUDA_VISIBLE_DEVICES" >> "{job_events}"\n'
        f'while [ ! -f "{release_j2}" ]; do sleep 0.05; done\n'
    )

    session_mod.main(['set-fallback', str(session_dir), '--script', str(fb_script), '--cwd', str(tmp_path)])

    proc = sp.Popen(
        [sys.executable, str(SCRIPTS_DIR / 'gpu_session.py'), 'run', str(session_dir),
         '--poll-interval', '0.05', '--skip-quota-check'],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES='0,1,2,3', SESSION_IDLE_SECONDS='0'),
    )

    def read_state():
        p = session_dir / 'state.json'
        return json.loads(p.read_text()) if p.exists() else {}

    def wait_until(predicate, timeout=10.0, msg=''):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.05)
        raise AssertionError(f'Timeout waiting for condition: {msg}; state={read_state()}')

    try:
        # 1. Initially 4 independent 1-GPU fallback workers run on GPUs 0,1,2,3.
        wait_until(
            lambda: read_state().get('fallback_gpus') == ['0', '1', '2', '3'],
            msg='4 independent 1-GPU fallback workers',
        )
        initial_pids = dict(read_state()['fallback_pids'])
        assert len(set(initial_pids.values())) == 4

        # 2. Enqueue K=2 job j1 -> takes 0,1; workers on 2,3 MUST NOT restart (same PIDs!).
        session_mod.main(['add', str(session_dir), '--script', str(j1_script), '--cwd', str(tmp_path), '--name', 'j1', '--gpus', '2'])
        wait_until(
            lambda: job_events.exists() and 'j1:0,1' in job_events.read_text().splitlines(),
            msg='j1 on 0,1',
        )
        st = read_state()
        assert st['fallback_gpus'] == ['2', '3']
        assert st['fallback_pids']['2'] == initial_pids['2']
        assert st['fallback_pids']['3'] == initial_pids['3']

        # 3. Enqueue second K=2 job j2 -> preempts 2,3; both run in parallel.
        session_mod.main(['add', str(session_dir), '--script', str(j2_script), '--cwd', str(tmp_path), '--name', 'j2', '--gpus', '2'])
        wait_until(
            lambda: 'j2:2,3' in job_events.read_text().splitlines(),
            msg='j2 parallel on 2,3',
        )
        st = read_state()
        assert len(st['active_items']) == 2
        assert st['fallback_active'] is False
        assert st['fallback_gpus'] == []

        # 4. Finish j1 -> 1-GPU fallbacks spawn on 0,1 while j2 keeps running on 2,3.
        release_j1.write_text('go')
        wait_until(
            lambda: read_state().get('fallback_gpus') == ['0', '1'],
            msg='1-GPU fallbacks reclaimed 0,1',
        )
        pids_01 = dict(read_state()['fallback_pids'])

        # 5. Finish j2 -> 1-GPU fallbacks spawn on 2,3 without restarting 0,1!
        release_j2.write_text('go')
        wait_until(
            lambda: read_state().get('fallback_gpus') == ['0', '1', '2', '3'],
            msg='all 4 GPUs covered by 1-GPU fallbacks',
        )
        st = read_state()
        assert st['fallback_pids']['0'] == pids_01['0']
        assert st['fallback_pids']['1'] == pids_01['1']

        # 6. Drain cleanly.
        session_mod.main(['drain', str(session_dir)])
        assert proc.wait(timeout=15) == 0
        final_state = read_state()
        assert final_state['state'] == 'drained'
        assert final_state['completed_count'] == 2
        assert final_state['failed_count'] == 0
        assert list((session_dir / 'runs').glob('fallback-*.log')) == []
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5)


def test_default_five_day_time_limit_and_shorthands():
    cfg = submit_mod.plan(_Args(gpus=4, model='H100'))
    assert cfg['time_limit'] == '5-00:00:00'
    assert cfg['standby_enabled'] is True
    assert cfg['is_standby'] is False

    assert submit_mod.normalize_time_limit(days=5) == '5-00:00:00'
    assert submit_mod.normalize_time_limit(days=1.5) == '1-12:00:00'
    assert submit_mod.normalize_time_limit('3d') == '3-00:00:00'
    assert submit_mod.normalize_time_limit('12h') == '12:00:00'
    assert submit_mod.normalize_time_limit('36h') == '1-12:00:00'
    assert submit_mod.normalize_time_limit('UNLIMITED') == 'UNLIMITED'

    cfg_days = submit_mod.plan(_Args(gpus=2, model='A100', days=3, no_standby=True))
    assert cfg_days['time_limit'] == '3-00:00:00'
    assert cfg_days['standby_enabled'] is False


def test_submit_creates_paired_pending_standby_without_overwriting_current(tmp_path, monkeypatch, capsys):
    base_dir = tmp_path / 'gpu-runs'
    fb_script = tmp_path / 'fb.sh'
    fb_script.write_text('#!/bin/bash\nexit 0\n')

    sbatch_calls = []
    job_counter = iter(['10001', '10002'])

    def fake_which(name):
        return f'/usr/bin/{name}' if name in ('sbatch', 'squeue', 'scontrol', 'scancel') else None

    def fake_check_output(cmd, **kwargs):
        if cmd[0] == 'squeue':
            return ''
        if cmd[0] == 'sbatch':
            sbatch_calls.append(list(cmd))
            return next(job_counter) + '\n'
        raise AssertionError(f'Unexpected command: {cmd}')

    monkeypatch.setattr(submit_mod.shutil, 'which', fake_which)
    monkeypatch.setattr(submit_mod.sp, 'check_output', fake_check_output)

    rc = submit_mod.main([
        '--gpus', '4', '--model', 'H100',
        '--fallback-script', str(fb_script),
        '--fallback-cwd', str(tmp_path),
        '--base-dir', str(base_dir),
    ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)

    # Two sbatch calls: primary 10001 (5-00:00:00) and standby 10002 (afterany:10001, 5-00:00:00).
    assert len(sbatch_calls) == 2
    assert '--time=5-00:00:00' in sbatch_calls[0]
    assert not any(a.startswith('--dependency=') for a in sbatch_calls[0])
    assert '--time=5-00:00:00' in sbatch_calls[1]
    assert '--dependency=afterany:10001' in sbatch_calls[1]

    # Current symlink MUST stay on the primary job 10001, NOT the pending standby 10002!
    primary_dir = Path(out['directory'])
    standby_dir = Path(out['standby']['directory'])
    assert out['job_id'] == '10001'
    assert out['standby']['job_id'] == '10002'
    assert (base_dir / 'current').resolve() == primary_dir.resolve()
    assert primary_dir != standby_dir

    # Standby metadata and fallback.json are populated in both directories.
    sb_meta = json.loads((primary_dir / 'standby.json').read_text())
    assert sb_meta['job_id'] == '10002'
    assert sb_meta['after_job'] == '10001'
    sb_sub = json.loads((standby_dir / 'submission.json').read_text())
    assert sb_sub['is_standby'] is True
    assert sb_sub['standby_enabled'] is True
    assert sb_sub['predecessor_dir'] == str(primary_dir)
    assert json.loads((standby_dir / 'fallback.json').read_text())['script'] == str(fb_script.resolve())


def test_find_reusable_session_prefers_running_primary_over_pending_standby(tmp_path, monkeypatch):
    cfg = submit_mod.plan(_Args(gpus=4, model='H100'))
    primary_dir = tmp_path / 'primary'
    standby_dir = tmp_path / 'standby'
    primary_dir.mkdir()
    standby_dir.mkdir()
    (primary_dir / 'submission.json').write_text(json.dumps({'job_id': '20001', 'is_standby': False}))
    (standby_dir / 'submission.json').write_text(json.dumps({
        'job_id': '20002', 'is_standby': True, 'after_job': '20001',
    }))

    def fake_check_output(cmd, **kwargs):
        if cmd[0] == 'squeue':
            # Deliberately list PENDING standby BEFORE RUNNING primary.
            return (
                '20002|PENDING|gres/gpu:4|experiment_runner|PH100q,NH100q\n'
                '20001|RUNNING|gres/gpu:4|experiment_runner|PH100q,NH100q\n'
            )
        jid = cmd[-1]
        wd = standby_dir if jid == '20002' else primary_dir
        return f'JobId={jid} JobName=experiment_runner AllocTRES=gres/gpu=4 ReqTRES=gres/gpu=4 WorkDir={wd}'

    monkeypatch.setattr(submit_mod.sp, 'check_output', fake_check_output)
    reused = submit_mod.find_reusable_session('thanhdo', cfg)
    assert reused['job_id'] == '20001'
    assert reused['state'] == 'RUNNING'


def test_add_ensures_standby_reuses_live_and_recreates_missing(tmp_path, monkeypatch, capsys):
    base_dir = tmp_path / 'gpu-runs'
    session_dir = base_dir / 'run-primary'
    (session_dir / 'queue').mkdir(parents=True)
    (session_dir / 'runs').mkdir(parents=True)
    (session_dir / 'submission.json').write_text(json.dumps({
        'job_id': '30001',
        'gpus': 4,
        'model': 'H100',
        'partitions': 'PH100q,NH100q',
        'time_limit': '5-00:00:00',
        'idle_seconds': 0,
        'max_quota': 5,
        'base_dir': str(base_dir),
        'script_origin': str(SCRIPTS_DIR),
        'standby_enabled': True,
        'is_standby': False,
    }))
    (session_dir / 'fallback.json').write_text(json.dumps({'script': '/tmp/fb.sh', 'cwd': str(tmp_path)}))

    exp = tmp_path / 'exp.sh'
    exp.write_text('#!/bin/bash\necho hi\n')

    live_jobs = {}
    spawned_cmds = []

    def fake_which(name):
        return f'/usr/bin/{name}' if name in ('sbatch', 'squeue', 'scancel') else None

    def fake_check_output(cmd, **kwargs):
        if cmd[0] == 'squeue':
            jid = cmd[2]
            if jid in live_jobs:
                return f'{jid}|PENDING|0:00|5-00:00:00|5-00:00:00||PH100q|Dependency\n'
            return ''
        # Subprocess call to submit_gpu_session.py
        spawned_cmds.append(list(cmd))
        new_dir = base_dir / f'run-standby-{len(spawned_cmds)}'
        new_dir.mkdir(parents=True, exist_ok=True)
        new_jid = str(30001 + len(spawned_cmds))
        live_jobs[new_jid] = new_dir
        return json.dumps({
            'job_id': new_jid,
            'directory': str(new_dir),
            'time_limit': '5-00:00:00',
        })

    monkeypatch.setattr(session_mod.shutil, 'which', fake_which)
    monkeypatch.setattr(session_mod.sp, 'check_output', fake_check_output)

    # First add: no standby yet -> creates 30002 (--after 30001 --is-standby --no-update-current).
    session_mod.main(['add', str(session_dir), '--script', str(exp), '--cwd', str(tmp_path), '--gpus', '2'])
    out1 = json.loads(capsys.readouterr().out)
    assert out1['standby']['action'] == 'created'
    assert out1['standby']['job_id'] == '30002'
    assert len(spawned_cmds) == 1
    assert '--after' in spawned_cmds[0] and '30001' in spawned_cmds[0]
    assert '--is-standby' in spawned_cmds[0]
    assert '--no-update-current' in spawned_cmds[0]
    assert (live_jobs['30002'] / 'fallback.json').is_file()

    # Second add while 30002 is still PENDING -> reuses 30002, does NOT submit a duplicate!
    session_mod.main(['add', str(session_dir), '--script', str(exp), '--cwd', str(tmp_path), '--gpus', '2'])
    out2 = json.loads(capsys.readouterr().out)
    assert out2['standby']['action'] == 'reused'
    assert out2['standby']['job_id'] == '30002'
    assert len(spawned_cmds) == 1

    # Simulate 30002 disappearing -> third add automatically creates 30003.
    live_jobs.pop('30002')
    session_mod.main(['add', str(session_dir), '--script', str(exp), '--cwd', str(tmp_path), '--gpus', '1'])
    out3 = json.loads(capsys.readouterr().out)
    assert out3['standby']['action'] == 'created'
    assert out3['standby']['job_id'] == '30003'
    assert len(spawned_cmds) == 2


def test_standby_takeover_promotes_current_migrates_queue_and_chains_next(tmp_path, monkeypatch):
    base_dir = tmp_path / 'gpu-runs'
    pred_dir = base_dir / 'run-1'
    sb_dir = base_dir / 'run-2'
    for d in (pred_dir, sb_dir):
        (d / 'queue').mkdir(parents=True)
        (d / 'runs').mkdir(parents=True)

    # Current initially points to predecessor run-1.
    session_mod.update_current_link(base_dir, pred_dir)

    # Predecessor had an unstarted queued job and an updated fallback.json.
    marker = tmp_path / 'migrated_ran.txt'
    exp = tmp_path / 'migrated.sh'
    exp.write_text(f'#!/bin/bash\necho ran_in_standby > "{marker}"\n')
    session_mod.main(['add', str(pred_dir), '--script', str(exp), '--cwd', str(tmp_path), '--no-ensure-standby'])
    (pred_dir / 'fallback.json').write_text(json.dumps({'script': '/tmp/new_fb.sh', 'cwd': str(tmp_path)}))

    # Standby run-2 metadata points back to predecessor run-1.
    (sb_dir / 'submission.json').write_text(json.dumps({
        'job_id': '40002',
        'gpus': 2,
        'model': 'H100',
        'partitions': 'PH100q,NH100q',
        'time_limit': '5-00:00:00',
        'base_dir': str(base_dir),
        'script_origin': str(SCRIPTS_DIR),
        'is_standby': True,
        'standby_enabled': True,
        'predecessor_dir': str(pred_dir),
    }))

    chained = []

    def fake_ensure(sdir, **kwargs):
        chained.append(str(sdir))
        info = {'action': 'created', 'job_id': '40003', 'directory': str(base_dir / 'run-3'), 'after_job': '40002'}
        session_mod.atomic_write_json(Path(sdir) / 'standby.json', info)
        return info

    monkeypatch.setattr(session_mod, 'ensure_standby', fake_ensure)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0,1')
    monkeypatch.setenv('SESSION_IDLE_SECONDS', '0')

    # Drain after running migrated item (keep_standby not relevant here since we touch .drain after takeover).
    # Instead, run promote_standby_on_start + full cmd_run where migrated item itself touches .drain!
    exp.write_text(
        f'#!/bin/bash\n'
        f'echo ran_in_standby > "{marker}"\n'
        f'touch "{sb_dir}/.drain"\n'
    )

    rc = session_mod.main(['run', str(sb_dir), '--poll-interval', '0.05', '--skip-quota-check'])
    assert rc == 0
    assert (base_dir / 'current').resolve() == sb_dir.resolve()
    assert marker.read_text().strip() == 'ran_in_standby'
    assert list((pred_dir / 'queue').glob('*.json')) == []
    assert json.loads((sb_dir / 'fallback.json').read_text())['script'] == '/tmp/new_fb.sh'
    assert chained == [str(sb_dir.resolve())]
    state = json.loads((sb_dir / 'state.json').read_text())
    assert state['standby_job_id'] == '40003'


def test_stop_and_drain_cancel_standby_first_unless_keep_standby(tmp_path, monkeypatch, capsys):
    session_dir = tmp_path / 'session'
    session_dir.mkdir()
    (session_dir / 'submission.json').write_text(json.dumps({'job_id': '50001'}))
    (session_dir / 'standby.json').write_text(json.dumps({'job_id': '50002', 'directory': str(tmp_path / 'sb')}))

    cancel_order = []

    def fake_which(name):
        return f'/usr/bin/{name}' if name == 'scancel' else None

    def fake_run(cmd, **kwargs):
        cancel_order.append(tuple(cmd))
        return sp.CompletedProcess(cmd, 0, stdout='', stderr='')

    def fake_check_call(cmd, **kwargs):
        cancel_order.append(tuple(cmd))
        return 0

    monkeypatch.setattr(session_mod.shutil, 'which', fake_which)
    monkeypatch.setattr(session_mod.sp, 'run', fake_run)
    monkeypatch.setattr(session_mod.sp, 'check_call', fake_check_call)

    # Default stop cancels standby 50002 BEFORE active 50001.
    session_mod.main(['stop', str(session_dir)])
    out = json.loads(capsys.readouterr().out)
    assert cancel_order == [('scancel', '50002'), ('scancel', '50001')]
    assert out['cancelled_standby_job_id'] == '50002'

    # stop --keep-standby cancels ONLY active 50001 so 50002 takes over.
    cancel_order.clear()
    session_mod.main(['stop', str(session_dir), '--keep-standby'])
    out2 = json.loads(capsys.readouterr().out)
    assert cancel_order == [('scancel', '50001')]
    assert out2['kept_standby_job_id'] == '50002'

    # Default drain cancels standby 50002 and touches .drain.
    cancel_order.clear()
    session_mod.main(['drain', str(session_dir)])
    out3 = json.loads(capsys.readouterr().out)
    assert cancel_order == [('scancel', '50002')]
    assert out3['cancelled_standby_job_id'] == '50002'
    assert (session_dir / '.drain').exists()


def test_rotate_reuses_existing_standby_when_specs_unchanged(tmp_path, monkeypatch, capsys):
    base_dir = tmp_path / 'gpu-runs'
    old_dir = base_dir / 'run-1'
    sb_dir = base_dir / 'run-2'
    for d in (old_dir, sb_dir):
        (d / 'queue').mkdir(parents=True)
    (old_dir / 'submission.json').write_text(json.dumps({
        'job_id': '60001', 'gpus': 4, 'model': 'H100', 'time_limit': '5-00:00:00', 'base_dir': str(base_dir),
    }))
    (old_dir / 'standby.json').write_text(json.dumps({'job_id': '60002', 'directory': str(sb_dir)}))
    (old_dir / 'queue' / 'item1.json').write_text(json.dumps({'item_id': 'item1'}))
    (old_dir / 'fallback.json').write_text(json.dumps({'script': '/tmp/fb.sh'}))
    session_mod.update_current_link(base_dir, old_dir)

    monkeypatch.setattr(
        session_mod,
        'get_slurm_job_info',
        lambda jid: {'job_id': str(jid), 'state': 'PENDING', 'reason': 'Dependency'},
    )

    rc = session_mod.main(['rotate', str(old_dir)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out['rotated'] is True
    assert out['reused_standby'] is True
    assert out['new_job_id'] == '60002'
    assert out['migrated_queue_items'] == ['item1']
    assert (old_dir / '.drain').exists()
    assert (sb_dir / 'queue' / 'item1.json').is_file()
    assert (sb_dir / 'fallback.json').is_file()
    assert (base_dir / 'current').resolve() == sb_dir.resolve()


def test_standby_quota_abort_does_not_promote_or_chain(tmp_path, monkeypatch):
    base_dir = tmp_path / 'gpu-runs'
    pred_dir = base_dir / 'run-1'
    sb_dir = base_dir / 'run-2'
    for d in (pred_dir, sb_dir):
        (d / 'queue').mkdir(parents=True)
        (d / 'runs').mkdir(parents=True)
    session_mod.update_current_link(base_dir, pred_dir)
    (sb_dir / 'submission.json').write_text(json.dumps({
        'job_id': '70002',
        'gpus': 4,
        'model': 'H100',
        'time_limit': '5-00:00:00',
        'base_dir': str(base_dir),
        'is_standby': True,
        'standby_enabled': True,
        'predecessor_dir': str(pred_dir),
    }))

    chained = []
    monkeypatch.setattr(session_mod, 'get_running_gpu_count', lambda _user: 8)
    monkeypatch.setattr(session_mod, 'ensure_standby', lambda *a, **kw: chained.append(a))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0,1,2,3')
    monkeypatch.setenv('SESSION_MAX_QUOTA', '5')

    rc = session_mod.main(['run', str(sb_dir), '--poll-interval', '0.05'])
    assert rc == 2
    assert (base_dir / 'current').resolve() == pred_dir.resolve()
    assert chained == []


def test_status_displays_duration_and_standby_info(tmp_path, monkeypatch, capsys):
    session_dir = tmp_path / 'run-1'
    session_dir.mkdir()
    (session_dir / 'submission.json').write_text(json.dumps({
        'job_id': '80001',
        'gpus': 4,
        'model': 'H100',
        'partitions': 'PH100q,NH100q',
        'time_limit': '5-00:00:00',
        'standby_enabled': True,
    }))
    (session_dir / 'state.json').write_text(json.dumps({
        'state': 'fallback',
        'cuda_visible_devices': '0,1,2,3',
        'fallback_active': True,
        'fallback_gpus': ['0', '1', '2', '3'],
    }))
    (session_dir / 'standby.json').write_text(json.dumps({
        'job_id': '80002',
        'directory': str(tmp_path / 'run-2'),
        'time_limit': '5-00:00:00',
    }))

    def fake_info(jid):
        if str(jid) == '80001':
            return {
                'job_id': '80001',
                'state': 'RUNNING',
                'elapsed': '1-02:30:00',
                'time_limit': '5-00:00:00',
                'time_left': '3-21:30:00',
                'node': 'node06',
                'partition': 'PH100q',
                'reason': 'None',
            }
        return {
            'job_id': '80002',
            'state': 'PENDING',
            'elapsed': '0:00',
            'time_limit': '5-00:00:00',
            'time_left': '5-00:00:00',
            'node': '',
            'partition': 'PH100q',
            'reason': 'Dependency',
        }

    monkeypatch.setattr(session_mod, 'get_slurm_job_info', fake_info)
    rc = session_mod.main(['status', str(session_dir)])
    assert rc == 0
    txt = capsys.readouterr().out
    assert 'elapsed=1-02:30:00 limit=5-00:00:00 left=3-21:30:00' in txt
    assert 'Standby:    80002  (Slurm: PENDING Dependency limit=5-00:00:00)' in txt
    assert 'WARNING:' not in txt


