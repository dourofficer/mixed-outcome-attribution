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
