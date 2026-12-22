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
