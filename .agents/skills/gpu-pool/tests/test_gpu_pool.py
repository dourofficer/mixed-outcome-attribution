"""Unit and local integration tests for the simplified gpu-pool skill (no GPU/Slurm required)."""
import json
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
import time
from unittest import mock

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS_DIR))
import gpu_pool  # noqa: E402


def test_quota_resolution_precedence(tmp_path, monkeypatch):
    monkeypatch.delenv('GPU_QUOTA', raising=False)
    monkeypatch.setattr(gpu_pool, 'detect_slurm_gpu_quota', lambda _u: None)

    # 1. Nothing configured -> unset (not hardcoded!)
    assert gpu_pool.resolve_max_quota(tmp_path) == (None, 'unset')

    # 2. sacctmgr auto-detection works when config/env/flag unset
    monkeypatch.setattr(gpu_pool, 'detect_slurm_gpu_quota', lambda _u: 6)
    assert gpu_pool.resolve_max_quota(tmp_path) == (6, 'sacctmgr')

    # 3. config.json overrides sacctmgr
    gpu_pool.atomic_write_json(tmp_path / 'config.json', {'max_gpus': 8})
    assert gpu_pool.resolve_max_quota(tmp_path) == (8, 'config.json')

    # 4. GPU_QUOTA env overrides config.json
    monkeypatch.setenv('GPU_QUOTA', '5')
    assert gpu_pool.resolve_max_quota(tmp_path) == (5, 'env:GPU_QUOTA')

    # 5. Explicit CLI flag overrides everything
    assert gpu_pool.resolve_max_quota(tmp_path, explicit=4) == (4, 'flag')
    assert gpu_pool.resolve_max_quota(tmp_path, explicit=0) == (None, 'unlimited')


def test_config_cli_and_dry_run(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv('GPU_QUOTA', raising=False)
    monkeypatch.setattr(gpu_pool, 'detect_slurm_gpu_quota', lambda _u: None)

    rc = gpu_pool.main(['--base-dir', str(tmp_path), 'config', '--max-gpus', '8', '--default-time', '3d'])
    assert rc == 0
    cfg_out = json.loads(capsys.readouterr().out)
    assert cfg_out['effective_max_gpus'] == 8
    assert cfg_out['quota_source'] == 'config.json'
    assert cfg_out['config']['default_time'] == '3-00:00:00'

    rc = gpu_pool.main(['--base-dir', str(tmp_path), 'start', '--name', 'h100', '--gpus', '4', '--model', 'H100', '--dry-run'])
    assert rc == 0
    dry = json.loads(capsys.readouterr().out)
    assert dry['spec']['gpus'] == 4
    assert dry['spec']['time_limit'] == '3-00:00:00'
    assert dry['effective_max_gpus'] == 8
    assert dry['fallback']['mode'] == 'builtin'

    # Exceeding configured quota raises ValueError
    with pytest.raises(ValueError, match='quota 8'):
        gpu_pool.main(['--base-dir', str(tmp_path), 'start', '--name', 'too_big', '--gpus', '9', '--dry-run'])


def test_fallback_python_autodetect(tmp_path, monkeypatch):
    sdir = tmp_path / 'sess'
    sdir.mkdir()
    (sdir / 'fallback_train.py').write_text('# stub\n')

    # Repo dir with pyproject.toml + uv available -> uv run python
    repo = tmp_path / 'repo'
    repo.mkdir()
    (repo / 'pyproject.toml').write_text('[project]\nname = "x"\n')
    monkeypatch.setattr(gpu_pool.shutil, 'which', lambda name: '/usr/bin/uv' if name == 'uv' else '/usr/bin/python3')
    argv, cwd, _env, silent = gpu_pool.resolve_fallback_cmd(sdir, {'mode': 'builtin', 'cwd': str(repo)})
    assert argv[:3] == ['uv', 'run', 'python']
    assert cwd == str(repo)
    assert silent is True

    # Dir without pyproject.toml -> python3 fallback
    other = tmp_path / 'other'
    other.mkdir()
    argv2, _, _, _ = gpu_pool.resolve_fallback_cmd(sdir, {'mode': 'builtin', 'cwd': str(other)})
    assert argv2[0] == '/usr/bin/python3'

    # Disabled fallback -> None
    assert gpu_pool.resolve_fallback_cmd(sdir, {'disabled': True}) is None


def test_slot_packing_selective_fallback_preemption_and_drain(tmp_path):
    """Verify K<=N parallel packing on 4 virtual GPUs + selective preemption of ONLY K fallbacks + clean drain."""
    base_dir = tmp_path / 'pool'
    sdir = gpu_pool.session_path(base_dir, 'test4')
    (sdir / 'queue').mkdir(parents=True)
    (sdir / 'runs').mkdir(parents=True)

    gpu_pool.atomic_write_json(sdir / 'spec.json', {
        'name': 'test4', 'gpus': 4, 'model': 'H100', 'partitions': 'PH100q',
        'cpus': 16, 'memory': '128G', 'time_limit': '5-00:00:00', 'standby_enabled': False,
    })
    gpu_pool.atomic_write_json(sdir / 'jobs.json', {'active_job_id': '100', 'standby_job_id': None})

    fb_marker_dir = tmp_path / 'fb_markers'
    fb_marker_dir.mkdir()
    fb_script = tmp_path / 'fb.sh'
    fb_script.write_text(
        f'#!/bin/bash\n'
        f'echo "$$" > "{fb_marker_dir}/gpu_${{CUDA_VISIBLE_DEVICES}}.pid"\n'
        f'trap "exit 0" TERM INT\n'
        f'while true; do sleep 0.1; done\n'
    )
    fb_script.chmod(0o755)
    gpu_pool.atomic_write_json(sdir / 'fallback.json', {
        'mode': 'script', 'script': str(fb_script), 'cwd': str(tmp_path), 'env': {}, 'silent': True,
    })

    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0,1,2,3', SLURM_JOB_ID='100', GPU_POOL_DIR=str(base_dir))
    ctrl = sp.Popen(
        [sys.executable, str(SCRIPTS_DIR / 'gpu_pool.py'), '--base-dir', str(base_dir),
         'run', str(sdir), '--poll-interval', '0.1', '--skip-quota-check', '--skip-standby-chain'],
        env=env, stdout=sp.PIPE, stderr=sp.PIPE, text=True,
    )
    try:
        # Wait until all 4 fallbacks are running.
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            st = gpu_pool.read_json(sdir / 'state.json') or {}
            if len(st.get('fallback_gpus') or []) == 4:
                break
            time.sleep(0.1)
        st = gpu_pool.read_json(sdir / 'state.json')
        assert st['state'] == 'fallback'
        assert sorted(st['fallback_gpus']) == ['0', '1', '2', '3']
        initial_pids = dict(st['fallback_pids'])

        # Queue two 2-GPU jobs; they should run in parallel on disjoint GPUs (0,1 and 2,3) with distinct MASTER_PORTs.
        exp_out = tmp_path / 'exp_out'
        exp_out.mkdir()
        exp_script = tmp_path / 'exp.sh'
        exp_script.write_text(
            f'#!/bin/bash\n'
            f'echo "${{CUDA_VISIBLE_DEVICES}}|${{MASTER_PORT}}|${{TAG}}" > "{exp_out}/${{TAG}}.txt"\n'
            f'sleep 0.6\n'
        )
        exp_script.chmod(0o755)

        assert gpu_pool.main(['--base-dir', str(base_dir), 'add', '--name', 'test4', '--gpus', '2',
                              '--script', str(exp_script), '--cwd', str(tmp_path), '--label', 'jobA',
                              '--env', 'TAG=A', '--no-ensure-standby']) == 0
        # Wait briefly so jobA claims 2 GPUs while 2 fallbacks stay uninterrupted!
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            st = gpu_pool.read_json(sdir / 'state.json') or {}
            if len(st.get('active_items') or []) == 1:
                break
            time.sleep(0.05)
        st_mid = gpu_pool.read_json(sdir / 'state.json')
        assert len(st_mid['active_items']) == 1
        assert len(st_mid['fallback_gpus']) == 2
        for g in st_mid['fallback_gpus']:
            assert st_mid['fallback_pids'][g] == initial_pids[g]  # untouched!

        # Queue second 2-GPU job to pack concurrently with jobA.
        assert gpu_pool.main(['--base-dir', str(base_dir), 'add', '--name', 'test4', '--gpus', '2',
                              '--script', str(exp_script), '--cwd', str(tmp_path), '--label', 'jobB',
                              '--env', 'TAG=B', '--no-ensure-standby']) == 0

        # Touch drain so controller finishes both and exits 0.
        (sdir / '.drain').write_text('drain\n')
        rc = ctrl.wait(timeout=15)
        assert rc == 0

        a_gpus, a_port, _ = (exp_out / 'A.txt').read_text().strip().split('|')
        b_gpus, b_port, _ = (exp_out / 'B.txt').read_text().strip().split('|')
        assert set(a_gpus.split(',')).isdisjoint(set(b_gpus.split(',')))
        assert a_port != b_port

        final_st = gpu_pool.read_json(sdir / 'state.json')
        assert final_st['state'] == 'drained'
        assert final_st['completed'] == 2
        assert final_st['failed'] == 0
    finally:
        if ctrl.poll() is None:
            ctrl.terminate()
            ctrl.wait(timeout=5)


def test_standby_takeover_and_continuous_chaining(tmp_path, monkeypatch):
    """When Job B starts in the same named session dir, it promotes active_job_id and chains Job C."""
    base_dir = tmp_path / 'pool'
    sdir = gpu_pool.session_path(base_dir, 'chain')
    (sdir / 'queue').mkdir(parents=True)
    (sdir / 'runs').mkdir(parents=True)
    gpu_pool.atomic_write_json(sdir / 'spec.json', {
        'name': 'chain', 'gpus': 2, 'model': 'H100', 'partitions': 'PH100q',
        'cpus': 8, 'memory': '64G', 'time_limit': '5-00:00:00', 'standby_enabled': True,
    })
    gpu_pool.atomic_write_json(sdir / 'jobs.json', {'active_job_id': '1000', 'standby_job_id': '1001'})
    gpu_pool.atomic_write_json(sdir / 'fallback.json', {'disabled': True})
    (sdir / '.drain').write_text('stale-from-rotation\n')

    submitted = []

    def fake_submit(spec, session_dir, bdir, after_job=None):
        submitted.append((spec['name'], after_job))
        return ('1002', ['sbatch', '--mock'])

    monkeypatch.setattr(gpu_pool, 'submit_sbatch', fake_submit)
    monkeypatch.setattr(gpu_pool.shutil, 'which', lambda x: f'/usr/bin/{x}')
    monkeypatch.setenv('SLURM_JOB_ID', '1001')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0,1')

    # Trigger quick SIGTERM right after startup so cmd_run finishes cleanly.
    def stop_soon(_sec):
        os.kill(os.getpid(), signal.SIGTERM)

    monkeypatch.setattr(gpu_pool.time, 'sleep', stop_soon)
    args = gpu_pool.build_parser().parse_args([
        '--base-dir', str(base_dir), 'run', str(sdir), '--poll-interval', '0.05', '--skip-quota-check',
    ])
    rc = gpu_pool.cmd_run(args)

    # External SIGTERM exits 143 (not 0), stale .drain was cleared, Job B promoted, Job C chained after 1001.
    assert rc == 143
    assert not (sdir / '.drain').exists()
    jobs = gpu_pool.read_json(sdir / 'jobs.json')
    assert jobs['active_job_id'] == '1001'
    assert jobs['standby_job_id'] == '1002'
    assert submitted == [('chain', '1001')]


def test_default_unlimited_and_soft_rotate_config(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv('GPU_QUOTA', raising=False)
    monkeypatch.setattr(gpu_pool, 'detect_slurm_gpu_quota', lambda _u: None)

    # Fresh start defaults to UNLIMITED Slurm time + 5-day soft rotation + job_name=experiment_runner.
    rc = gpu_pool.main(['--base-dir', str(tmp_path), 'start', '--name', 'h100', '--gpus', '4', '--model', 'H100', '--dry-run'])
    assert rc == 0
    dry = json.loads(capsys.readouterr().out)
    assert dry['spec']['time_limit'] == 'UNLIMITED'
    assert dry['spec']['rotate_after_days'] == 5.0
    assert dry['spec']['job_name'] == 'experiment_runner'
    assert '--job-name=experiment_runner' in dry['sbatch_cmd']
    assert '--time=UNLIMITED' in dry['sbatch_cmd']

    # Finite --days disables soft-rotation unless explicitly requested.
    rc = gpu_pool.main(['--base-dir', str(tmp_path), 'start', '--name', 'eval1', '--gpus', '1', '--days', '1', '--dry-run'])
    assert rc == 0
    dry_finite = json.loads(capsys.readouterr().out)
    assert dry_finite['spec']['time_limit'] == '1-00:00:00'
    assert dry_finite['spec']['rotate_after_days'] == 0.0

    # Config --rotate-after-days updates default for UNLIMITED sessions.
    rc = gpu_pool.main(['--base-dir', str(tmp_path), 'config', '--rotate-after-days', '7'])
    assert rc == 0
    cfg_out = json.loads(capsys.readouterr().out)
    assert cfg_out['effective_rotate_after_days'] == 7.0
    rc = gpu_pool.main(['--base-dir', str(tmp_path), 'start', '--name', 'h100b', '--gpus', '4', '--dry-run'])
    assert rc == 0
    assert json.loads(capsys.readouterr().out)['spec']['rotate_after_days'] == 7.0


def test_startup_quota_grace_retry_and_no_corruption_on_abort(tmp_path, monkeypatch):
    """Transient J1->J2 overlap passes via grace retry; persistent over-quota aborts without corrupting jobs.json."""
    base_dir = tmp_path / 'pool'
    sdir = gpu_pool.session_path(base_dir, 'grace')
    (sdir / 'queue').mkdir(parents=True)
    (sdir / 'runs').mkdir(parents=True)
    gpu_pool.atomic_write_json(base_dir / 'config.json', {'max_gpus': 8})
    gpu_pool.atomic_write_json(sdir / 'spec.json', {
        'name': 'grace', 'gpus': 4, 'model': 'H100', 'partitions': 'PH100q',
        'cpus': 16, 'memory': '128G', 'time_limit': 'UNLIMITED', 'rotate_after_days': 0.0, 'standby_enabled': False,
    })
    gpu_pool.atomic_write_json(sdir / 'jobs.json', {'active_job_id': '2000', 'standby_job_id': '2001'})
    gpu_pool.atomic_write_json(sdir / 'fallback.json', {'disabled': True})
    monkeypatch.setenv('SLURM_JOB_ID', '2001')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0,1,2,3')

    # Case 1: Persistent over-quota (12 > 8) aborts with rc=2 and leaves jobs.json intact (2000 still active).
    monkeypatch.setattr(gpu_pool, 'running_gpus', lambda _u: 12)
    args_fail = gpu_pool.build_parser().parse_args([
        '--base-dir', str(base_dir), 'run', str(sdir), '--poll-interval', '0.02', '--quota-grace', '0.1', '--skip-standby-chain',
    ])
    assert gpu_pool.cmd_run(args_fail) == 2
    assert gpu_pool.read_json(sdir / 'state.json')['state'] == 'aborted_quota'
    assert gpu_pool.read_json(sdir / 'jobs.json')['active_job_id'] == '2000'

    # Case 2: Transient overlap (12, 12, then 8) passes grace retry and promotes 2001!
    readings = iter([12, 12, 8])
    monkeypatch.setattr(gpu_pool, 'running_gpus', lambda _u: next(readings, 8))

    orig_sleep = time.sleep
    slept = {'n': 0}

    def sleep_then_term(sec):
        slept['n'] += 1
        if slept['n'] >= 4:
            os.kill(os.getpid(), signal.SIGTERM)
        else:
            orig_sleep(min(sec, 0.02))

    monkeypatch.setattr(gpu_pool.time, 'sleep', sleep_then_term)
    args_ok = gpu_pool.build_parser().parse_args([
        '--base-dir', str(base_dir), 'run', str(sdir), '--poll-interval', '0.02', '--quota-grace', '0.5', '--skip-standby-chain',
    ])
    assert gpu_pool.cmd_run(args_ok) == 143
    assert gpu_pool.read_json(sdir / 'jobs.json')['active_job_id'] == '2001'


def test_find_competing_older_pending_filters_correctly(monkeypatch):
    fake_squeue = '\n'.join([
        '100|alice|(Dependency)|gres/gpu:4',
        '101|bob|(JobHeldAdmin)|gres/gpu:4',
        '102|me|(Resources)|gres/gpu:4',
        '103|carol|(BeginTime)|gres/gpu:4',
        '104|dave|(Resources)|gres/gpu:4',
        '106|eve|(Priority)|gres/gpu:3',
    ])
    monkeypatch.setattr(gpu_pool, 'slurm_out', lambda _cmd, timeout=15: fake_squeue)
    # Standby 105: only dave (104, Resources, 4 GPUs) is an older competing eligible pending job.
    comp = gpu_pool.find_competing_older_pending('PH100q', 'me', '105')
    assert comp == [{'job_id': '104', 'user': 'dave', 'reason': '(Resources)', 'gpus': 4}]
    # Standby 103: nobody older is competing.
    assert gpu_pool.find_competing_older_pending('PH100q', 'me', '103') == []

    # GPU-count-aware check: releasing 3 GPUs on a full node (0 idle) -> 4-GPU dave cannot fit!
    monkeypatch.setattr(gpu_pool, 'node_idle_gpus', lambda _n: 0)
    assert gpu_pool.find_competing_older_pending('NH100q', 'me', '105', freeing_gpus=3, node='node07') == []
    # But if 1 GPU is already idle on node07 (1 + 3 = 4), 4-GPU dave CAN fit and blocks rotation!
    monkeypatch.setattr(gpu_pool, 'node_idle_gpus', lambda _n: 1)
    assert gpu_pool.find_competing_older_pending('NH100q', 'me', '105', freeing_gpus=3, node='node07') == [
        {'job_id': '104', 'user': 'dave', 'reason': '(Resources)', 'gpus': 4},
    ]
    # And for standby 107 on a full node (0 idle) releasing 3 GPUs: dave (4) skipped, eve (3) blocks!
    monkeypatch.setattr(gpu_pool, 'node_idle_gpus', lambda _n: 0)
    assert gpu_pool.find_competing_older_pending('NH100q', 'me', '107', freeing_gpus=3, node='node07') == [
        {'job_id': '106', 'user': 'eve', 'reason': '(Priority)', 'gpus': 3},
    ]


def test_soft_rotation_waits_for_active_preserves_queue_and_respects_gates(tmp_path, monkeypatch):
    """Verify max(rotate_after, last active job) finishes active, preserves queue/, and checks standby + queue gates."""
    base_dir = tmp_path / 'pool'
    sdir = gpu_pool.session_path(base_dir, 'softrot')
    (sdir / 'queue').mkdir(parents=True)
    (sdir / 'runs').mkdir(parents=True)
    gpu_pool.atomic_write_json(sdir / 'spec.json', {
        'name': 'softrot', 'gpus': 1, 'model': 'H100', 'partitions': 'PH100q',
        'cpus': 4, 'memory': '32G', 'time_limit': 'UNLIMITED',
        'rotate_after_days': 0.3 / 86400.0,  # ~0.3s soft-rotation timer
        'standby_enabled': True,
    })
    gpu_pool.atomic_write_json(sdir / 'jobs.json', {'active_job_id': '3000', 'standby_job_id': '3001'})
    gpu_pool.atomic_write_json(sdir / 'fallback.json', {'disabled': True})

    done_flag = tmp_path / 'job1.done'
    exp_script = tmp_path / 'run.sh'
    exp_script.write_text(f'#!/bin/bash\nsleep 0.6\necho ok > "{done_flag}"\n')
    exp_script.chmod(0o755)

    # Enqueue 2 single-GPU jobs on a 1-GPU pool: job1 starts immediately (0.6s > 0.3s soft timer),
    # job2 stays in queue/ and MUST NOT be pulled once soft-rotation triggers at 0.3s!
    assert gpu_pool.main(['--base-dir', str(base_dir), 'add', '--name', 'softrot', '--gpus', '1',
                          '--script', str(exp_script), '--cwd', str(tmp_path), '--label', 'job1', '--no-ensure-standby']) == 0
    assert gpu_pool.main(['--base-dir', str(base_dir), 'add', '--name', 'softrot', '--gpus', '1',
                          '--script', str(exp_script), '--cwd', str(tmp_path), '--label', 'job2', '--no-ensure-standby']) == 0

    monkeypatch.setenv('SLURM_JOB_ID', '3000')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    monkeypatch.setattr(gpu_pool, 'get_job_info', lambda jid: {'job_id': str(jid), 'state': 'PENDING'})
    monkeypatch.setattr(gpu_pool, 'find_competing_older_pending', lambda *_a, **_k: [])

    args = gpu_pool.build_parser().parse_args([
        '--base-dir', str(base_dir), 'run', str(sdir), '--poll-interval', '0.05', '--skip-quota-check',
    ])
    rc = gpu_pool.cmd_run(args)
    assert rc == 0
    assert done_flag.is_file()  # job1 finished completely past the 0.3s soft-rotation mark!
    st = gpu_pool.read_json(sdir / 'state.json')
    assert st['state'] == 'rotated'
    assert st['completed'] == 1
    # job2 was NOT started and remains safely in queue/ for standby 3001!
    remaining_q = list((sdir / 'queue').glob('*.json'))
    assert len(remaining_q) == 1
    assert gpu_pool.read_json(remaining_q[0])['label'] == 'job2'


def test_soft_rotation_postponed_on_competing_job_or_missing_standby(tmp_path, monkeypatch):
    """Soft-rotation refuses to exit if an older competing pending job exists OR standby is dead/missing."""
    base_dir = tmp_path / 'pool'
    sdir = gpu_pool.session_path(base_dir, 'gated')
    (sdir / 'queue').mkdir(parents=True)
    (sdir / 'runs').mkdir(parents=True)
    gpu_pool.atomic_write_json(sdir / 'spec.json', {
        'name': 'gated', 'gpus': 1, 'model': 'H100', 'partitions': 'PH100q',
        'cpus': 4, 'memory': '32G', 'time_limit': 'UNLIMITED',
        'rotate_after_days': 0.005 / 86400.0,
        'standby_enabled': True,
    })
    gpu_pool.atomic_write_json(sdir / 'jobs.json', {'active_job_id': '4000', 'standby_job_id': '4005'})
    gpu_pool.atomic_write_json(sdir / 'fallback.json', {'disabled': True})

    monkeypatch.setenv('SLURM_JOB_ID', '4000')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    monkeypatch.setattr(gpu_pool, 'get_job_info', lambda jid: {'job_id': str(jid), 'state': 'PENDING'})
    monkeypatch.setattr(
        gpu_pool, 'find_competing_older_pending',
        lambda *_a, **_k: [{'job_id': '4002', 'user': 'other', 'reason': '(Resources)', 'gpus': 1}],
    )

    orig_sleep = time.sleep
    ticks = {'n': 0}

    def stop_after_check(_sec):
        ticks['n'] += 1
        orig_sleep(0.01)
        if ticks['n'] >= 3:
            os.kill(os.getpid(), signal.SIGTERM)

    monkeypatch.setattr(gpu_pool.time, 'sleep', stop_after_check)
    args = gpu_pool.build_parser().parse_args([
        '--base-dir', str(base_dir), 'run', str(sdir), '--poll-interval', '0.01',
        '--rotate-retry-sec', '60', '--skip-quota-check',
    ])
    rc = gpu_pool.cmd_run(args)
    assert rc == 143  # stayed alive instead of rotating into competing job 4002!
    st = gpu_pool.read_json(sdir / 'state.json')
    assert '4002' in (st.get('warning') or '')
    assert st['state'] != 'rotated'

    # Case 2: Missing/dead standby (ensure_standby returns error) -> refuses to exit for rotation!
    ticks['n'] = 0
    monkeypatch.setattr(gpu_pool, 'get_job_info', lambda jid: {'job_id': str(jid), 'state': 'NOT_IN_QUEUE'})
    monkeypatch.setattr(gpu_pool, 'find_competing_older_pending', lambda *_a, **_k: [])
    monkeypatch.setattr(gpu_pool, 'submit_sbatch', lambda *_a, **_k: (_ for _ in ()).throw(OSError('sbatch down')))
    monkeypatch.setattr(gpu_pool.shutil, 'which', lambda x: f'/usr/bin/{x}')
    rc2 = gpu_pool.cmd_run(args)
    assert rc2 == 143
    st2 = gpu_pool.read_json(sdir / 'state.json')
    assert 'no live standby' in (st2.get('warning') or '')
    assert st2['state'] != 'rotated'


def test_periodic_standby_health_check_recreates_missing_standby(tmp_path, monkeypatch):
    """Periodic health check detects a dead standby mid-run and re-chains a fresh one."""
    base_dir = tmp_path / 'pool'
    sdir = gpu_pool.session_path(base_dir, 'health')
    (sdir / 'queue').mkdir(parents=True)
    (sdir / 'runs').mkdir(parents=True)
    gpu_pool.atomic_write_json(sdir / 'spec.json', {
        'name': 'health', 'gpus': 1, 'model': 'H100', 'partitions': 'PH100q',
        'cpus': 4, 'memory': '32G', 'time_limit': 'UNLIMITED',
        'rotate_after_days': 0.0, 'standby_enabled': True,
    })
    gpu_pool.atomic_write_json(sdir / 'jobs.json', {'active_job_id': '5000', 'standby_job_id': '5001'})
    gpu_pool.atomic_write_json(sdir / 'fallback.json', {'disabled': True})

    monkeypatch.setenv('SLURM_JOB_ID', '5000')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    monkeypatch.setattr(gpu_pool.shutil, 'which', lambda x: f'/usr/bin/{x}')

    # Startup sees 5001 alive; subsequent periodic check sees 5001 vanished -> submits 5002!
    sb_alive = {'ok': True}
    submitted = []

    def fake_info(jid):
        if str(jid) == '5001':
            return {'job_id': '5001', 'state': 'PENDING' if sb_alive['ok'] else 'NOT_IN_QUEUE'}
        return {'job_id': str(jid), 'state': 'PENDING'}

    def fake_submit(spec, _sdir, _bdir, after_job=None):
        submitted.append(after_job)
        return ('5002', ['sbatch'])

    monkeypatch.setattr(gpu_pool, 'get_job_info', fake_info)
    monkeypatch.setattr(gpu_pool, 'submit_sbatch', fake_submit)

    orig_sleep = time.sleep
    ticks = {'n': 0}

    def tick_and_kill(_sec):
        ticks['n'] += 1
        if ticks['n'] == 1:
            sb_alive['ok'] = False  # standby disappears after startup!
        orig_sleep(0.02)
        if ticks['n'] >= 4:
            os.kill(os.getpid(), signal.SIGTERM)

    monkeypatch.setattr(gpu_pool.time, 'sleep', tick_and_kill)
    args = gpu_pool.build_parser().parse_args([
        '--base-dir', str(base_dir), 'run', str(sdir), '--poll-interval', '0.01',
        '--standby-check-interval', '0.02', '--skip-quota-check',
    ])
    assert gpu_pool.cmd_run(args) == 143
    assert submitted == ['5000']
    assert gpu_pool.read_json(sdir / 'jobs.json')['standby_job_id'] == '5002'


def test_depth2_standby_chain_adoption_and_reverse_cancel(tmp_path, monkeypatch, capsys):
    """Depth-2 chain tops up J3 behind J2, adopts J3 on J2 takeover without duplicating, and cancels tail-first on stop."""
    base_dir = tmp_path / 'pool'
    sdir = gpu_pool.session_path(base_dir, 'deep')
    (sdir / 'queue').mkdir(parents=True)
    (sdir / 'runs').mkdir(parents=True)
    gpu_pool.atomic_write_json(sdir / 'spec.json', {
        'name': 'deep', 'gpus': 3, 'model': 'H100', 'partitions': 'NH100q', 'node': 'node07',
        'cpus': 12, 'memory': '96G', 'time_limit': 'UNLIMITED', 'rotate_after_days': 5.0,
        'standby_enabled': True, 'standby_depth': 1,
    })
    gpu_pool.atomic_write_json(sdir / 'jobs.json', {'active_job_id': '6000', 'standby_job_id': '6001'})
    gpu_pool.atomic_write_json(sdir / 'fallback.json', {'disabled': True})

    submitted = []
    next_id = iter(['6002', '6003'])

    def fake_submit(spec, _sdir, _bdir, after_job=None):
        jid = next(next_id)
        submitted.append((jid, after_job))
        return (jid, ['sbatch'])

    monkeypatch.setattr(gpu_pool, 'submit_sbatch', fake_submit)
    monkeypatch.setattr(gpu_pool, 'get_job_info', lambda jid: {'job_id': str(jid), 'state': 'PENDING'})
    monkeypatch.setattr(gpu_pool.shutil, 'which', lambda x: f'/usr/bin/{x}')

    # 1. `chain --depth 2` keeps existing 6001 and chains 6002 behind 6001!
    assert gpu_pool.main(['--base-dir', str(base_dir), 'chain', 'deep', '--depth', '2']) == 0
    out = json.loads(capsys.readouterr().out)
    assert out['standby']['standby_chain'] == ['6001', '6002']
    assert submitted == [('6002', '6001')]
    jobs = gpu_pool.read_json(sdir / 'jobs.json')
    assert jobs['standby_job_id'] == '6001'
    assert jobs['standby_chain'] == ['6001', '6002']

    # 2. When 6001 takes over, it adopts 6002 (no duplicate J3!) and chains 6003 behind 6002!
    monkeypatch.setenv('SLURM_JOB_ID', '6001')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0,1,2')
    monkeypatch.setattr(gpu_pool.time, 'sleep', lambda _s: os.kill(os.getpid(), signal.SIGTERM))
    args = gpu_pool.build_parser().parse_args([
        '--base-dir', str(base_dir), 'run', str(sdir), '--poll-interval', '0.02', '--skip-quota-check',
    ])
    assert gpu_pool.cmd_run(args) == 143
    jobs2 = gpu_pool.read_json(sdir / 'jobs.json')
    assert jobs2['active_job_id'] == '6001'
    assert jobs2['standby_job_id'] == '6002'
    assert jobs2['standby_chain'] == ['6002', '6003']
    assert submitted == [('6002', '6001'), ('6003', '6002')]

    # 3. `stop --drain` cancels standbys in REVERSE order (6003 before 6002) so 6003 never triggers!
    cancelled = []
    monkeypatch.setattr(gpu_pool, 'cancel_job', lambda jid: (cancelled.append(str(jid)) or True))
    assert gpu_pool.main(['--base-dir', str(base_dir), 'stop', 'deep', '--drain']) == 0
    assert cancelled == ['6003', '6002']
    assert gpu_pool.read_json(sdir / 'jobs.json')['standby_chain'] == []


def test_yield_to_and_tiered_yield_on_quota(tmp_path, monkeypatch):
    """node14 (yield_to=[node06]) yields a100 (yield_on_quota=True), survives node07 rotation, and yields tail-first to node06."""
    base_dir = tmp_path / 'pool'
    gpu_pool.atomic_write_json(base_dir / 'config.json', {'max_gpus': 8})

    def make_sess(name, gpus, active_id, chain, extra_spec=None):
        sd = gpu_pool.session_path(base_dir, name)
        (sd / 'queue').mkdir(parents=True)
        (sd / 'runs').mkdir(parents=True)
        sp_d = {
            'name': name, 'gpus': gpus, 'model': 'H100', 'partitions': 'PH100q',
            'cpus': 8, 'memory': '64G', 'time_limit': 'UNLIMITED', 'rotate_after_days': 0.0,
            'standby_enabled': False,
        }
        if extra_spec:
            sp_d.update(extra_spec)
        gpu_pool.atomic_write_json(sd / 'spec.json', sp_d)
        gpu_pool.atomic_write_json(sd / 'jobs.json', {
            'active_job_id': active_id, 'standby_job_id': chain[0] if chain else None, 'standby_chain': chain,
        })
        gpu_pool.atomic_write_json(sd / 'fallback.json', {'disabled': True})
        return sd

    s_a100 = make_sess('a100', 2, '9001', [], {'yield_on_quota': True})
    s_n14 = make_sess('node14', 4, '9100', ['9101', '9102'], {'yield_to': ['node06']})
    s_n07 = make_sess('node07', 3, '9200', ['9201'])
    s_n06 = make_sess('node06', 4, '9300', ['9301'])

    live_jobs = {'9001', '9100', '9101', '9102', '9200', '9201', '9300', '9301'}
    cancelled = []

    def fake_info(jid):
        return {'job_id': str(jid), 'state': 'RUNNING' if str(jid) in live_jobs else 'NOT_IN_QUEUE'}

    def fake_cancel(jid):
        cancelled.append(str(jid))
        live_jobs.discard(str(jid))
        return True

    monkeypatch.setattr(gpu_pool, 'get_job_info', fake_info)
    monkeypatch.setattr(gpu_pool, 'cancel_job', fake_cancel)
    monkeypatch.setattr(gpu_pool.time, 'sleep', lambda _s: os.kill(os.getpid(), signal.SIGTERM))

    # 1. node14 starts over quota (9 > 8): cancels a100 (9001), does NOT touch node07/node06, then passes quota (7 <= 8).
    monkeypatch.setattr(gpu_pool, 'running_gpus', lambda _u: 9 if '9001' in live_jobs else 7)
    monkeypatch.setenv('SLURM_JOB_ID', '9100')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0,1,2,3')
    args14 = gpu_pool.build_parser().parse_args([
        '--base-dir', str(base_dir), 'run', str(s_n14), '--poll-interval', '0.01', '--quota-grace', '0.2', '--skip-standby-chain',
    ])
    assert gpu_pool.cmd_run(args14) == 143
    assert cancelled == ['9001']
    assert '9100' in live_jobs

    # 2. node07 rotates (momentary 10 > 8 self-teardown overlap): MUST NOT cancel node14!
    cancelled.clear()
    readings = iter([10, 7])
    monkeypatch.setattr(gpu_pool, 'running_gpus', lambda _u: next(readings, 7))
    monkeypatch.setenv('SLURM_JOB_ID', '9201')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0,1,2')
    args07 = gpu_pool.build_parser().parse_args([
        '--base-dir', str(base_dir), 'run', str(s_n07), '--poll-interval', '0.01', '--quota-grace', '0.2', '--skip-standby-chain',
    ])
    orig_sleep = time.sleep
    ticks = {'n': 0}

    def sleep_once_then_term(_s):
        ticks['n'] += 1
        if ticks['n'] >= 2:
            os.kill(os.getpid(), signal.SIGTERM)
        else:
            orig_sleep(0.01)

    monkeypatch.setattr(gpu_pool.time, 'sleep', sleep_once_then_term)
    assert gpu_pool.cmd_run(args07) == 143
    assert cancelled == []
    assert '9100' in live_jobs

    # 3. node06 starts: unconditionally cancels node14 standbys TAIL-FIRST (9102, 9101) then active (9100), marks .drain & clears chain!
    cancelled.clear()
    monkeypatch.setattr(gpu_pool, 'running_gpus', lambda _u: 11 if '9100' in live_jobs else 7)
    monkeypatch.setenv('SLURM_JOB_ID', '9301')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0,1,2,3')
    monkeypatch.setattr(gpu_pool.time, 'sleep', lambda _s: os.kill(os.getpid(), signal.SIGTERM))
    args06 = gpu_pool.build_parser().parse_args([
        '--base-dir', str(base_dir), 'run', str(s_n06), '--poll-interval', '0.01', '--quota-grace', '0.2', '--skip-standby-chain',
    ])
    assert gpu_pool.cmd_run(args06) == 143
    assert cancelled == ['9102', '9101', '9100']
    assert (s_n14 / '.drain').exists()
    assert gpu_pool.read_json(s_n14 / 'jobs.json')['standby_chain'] == []
    assert (s_a100 / '.drain').exists()
