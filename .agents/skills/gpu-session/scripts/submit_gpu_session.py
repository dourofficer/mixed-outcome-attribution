#!/usr/bin/env python3
"""Submit or reuse a non-interactive Slurm GPU session on CCDS.

Run on the CCDS login node after loading the Slurm module:
    source /etc/profile.d/modules.sh
    module load slurm/slurm/24.11
    python3 .agents/skills/gpu-session/scripts/submit_gpu_session.py --gpus 4 --model H100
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
import subprocess as sp
import sys
import uuid

NODES = {
    'node01': ('A100', 'NA100q'),
    'node02': ('A100', 'PA100q'),
    'node03': ('A100', 'PA100q'),
    'node04': ('A100', 'PA10080q'),
    'node05': ('A100', 'PA100q'),
    'node13': ('A100', 'NA10040q'),
    'node06': ('H100', 'PH100q'),
    'node07': ('H100', 'NH100q'),
    'node08': ('A6000', 'RTXA6Kq'),
    'node09': ('A6000', 'RTXA6Kq'),
    'node10': ('A6000', 'RTXA6Kq'),
    'node11': ('A6000', 'RTXA6Kq'),
    'node15': ('A6000', 'RTXA6Kq'),
    'node16': ('A6000', 'RTXA6Kq'),
}

DEFAULT_PARTITIONS = {
    'H100': 'PH100q,NH100q',
    'A100': 'PA100q,NA100q,PA10080q,NA10040q',
    'A6000': 'RTXA6Kq',
}

DEFAULT_BASE_DIR = Path.home() / '.cache' / 'gpu-runs'


def parse_gpu_count(text):
    """Extract GPU count from Slurm TRES or GRES strings."""
    if not text:
        return 0
    for pattern in (r'gres/gpu(?::[^=,\s]+)?=(\d+)', r'gpu(?::[^:,\s]+)?:(\d+)'):
        match = re.search(pattern, text)
        if match:
            return int(match.group(1))
    return 0


def plan(args):
    max_quota = getattr(args, 'max_quota', 5)
    if not 1 <= args.gpus <= max_quota:
        raise ValueError(f'GPU request must be in 1..{max_quota} (got {args.gpus})')
    if args.idle_seconds < 0:
        raise ValueError('idle_seconds must be >= 0')
    model = args.model or (NODES[args.node][0] if args.node else 'H100')
    if args.node and NODES[args.node][0] != model:
        raise ValueError(f'Node {args.node} ({NODES[args.node][0]}) does not match model {model}')
    if args.partition:
        partitions = args.partition
    elif args.node:
        partitions = NODES[args.node][1]
    else:
        partitions = DEFAULT_PARTITIONS[model]
    cpus = args.cpus if args.cpus is not None else max(4, 4 * args.gpus)
    memory = args.mem if args.mem is not None else f'{min(128, 32 * args.gpus)}G'
    return {
        'gpus': args.gpus,
        'model': model,
        'node': args.node,
        'partitions': partitions,
        'name': 'experiment_runner',
        'time_limit': getattr(args, 'time_limit', 'UNLIMITED') or 'UNLIMITED',
        'idle_seconds': args.idle_seconds,
        'max_quota': max_quota,
        'cpus': cpus,
        'memory': memory,
        'after_job': args.after,
        'exclude': getattr(args, 'exclude', None),
    }


def update_current_link(base_dir, session_dir):
    """Atomically point <base_dir>/current to session_dir."""
    current = base_dir / 'current'
    tmp_link = base_dir / f'.current.{uuid.uuid4().hex[:8]}'
    os.symlink(str(session_dir), tmp_link)
    os.replace(tmp_link, current)


def running_gpu_total(user):
    """Return total currently RUNNING GPUs across all jobs for user."""
    out = sp.check_output(
        ['squeue', '-u', user, '-t', 'RUNNING', '-h', '-o', '%i|%b'],
        text=True,
        timeout=20,
    )
    total = 0
    for line in out.splitlines():
        if not line.strip():
            continue
        job_id, tres = line.split('|', 1)
        n = parse_gpu_count(tres)
        if n == 0:
            try:
                info = sp.check_output(['scontrol', 'show', 'job', '-o', job_id], text=True, timeout=20)
                fields = dict(re.findall(r'(\w+)=(\S+)', info))
                n = parse_gpu_count(fields.get('AllocTRES', '')) or parse_gpu_count(fields.get('ReqTRES', ''))
            except sp.SubprocessError:
                n = 0
        total += n
    return total


def find_reusable_session(user, config):
    """Return existing RUNNING/PENDING experiment_runner job matching config, or None."""
    queue = sp.check_output(
        ['squeue', '-u', user, '-h', '-o', '%i|%T|%b|%j|%P'],
        text=True,
        timeout=20,
    )
    wanted_parts = set(config['partitions'].split(','))
    for line in queue.splitlines():
        if not line.strip():
            continue
        job, state, _gres, name, partitions = line.split('|', 4)
        if state not in ('RUNNING', 'PENDING', 'CONFIGURING') or name != config['name']:
            continue
        info = sp.check_output(['scontrol', 'show', 'job', '-o', job], text=True, timeout=20)
        fields = dict(re.findall(r'(\w+)=(\S+)', info))
        work_dir = fields.get('WorkDir')
        if work_dir and (Path(work_dir) / '.drain').exists():
            continue
        count = (
            parse_gpu_count(fields.get('AllocTRES', ''))
            or parse_gpu_count(fields.get('ReqTRES', ''))
            or parse_gpu_count(_gres)
        )
        nodes = {fields.get('NodeList'), fields.get('ReqNodeList')}
        if (
            count == config['gpus']
            and (set(partitions.split(',')) & wanted_parts)
            and (not config['node'] or config['node'] in nodes)
        ):
            return {
                'reused': True,
                'job_id': job,
                'state': state,
                'directory': work_dir,
            }
    return None


def build_sbatch_command(config, root):
    cmd = [
        'sbatch',
        '--parsable',
        '--export=ALL',
        '--job-name=' + config['name'],
        '--partition=' + config['partitions'],
        '--gres=gpu:' + str(config['gpus']),
        '--cpus-per-task=' + str(config['cpus']),
        '--mem=' + str(config['memory']),
        '--time=' + config['time_limit'],
        '--output=' + str(root / 'slurm-%j.out'),
        '--error=' + str(root / 'slurm-%j.err'),
    ]
    if config['node']:
        cmd.append('--nodelist=' + config['node'])
    if config.get('exclude'):
        cmd.append('--exclude=' + config['exclude'])
    if config['after_job']:
        cmd.append('--dependency=afterany:' + str(config['after_job']))
    cmd.append(str(root / 'experiment_runner.sbatch'))
    return cmd


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpus', type=int, default=4, help='Number of GPUs to reserve (1..5, default 4)')
    parser.add_argument('--model', choices=['H100', 'A100', 'A6000'], help='GPU model (default H100 unless --node set)')
    parser.add_argument('--partition', help='Explicit Slurm partition or comma-separated list (overrides --model default)')
    parser.add_argument('--node', choices=sorted(NODES), help='Pin to a specific compute node')
    parser.add_argument('--exclude', help='Comma-separated nodes to exclude (e.g. node01)')
    parser.add_argument('--cpus', type=int, help='CPUs per task (default: 4 * gpus)')
    parser.add_argument('--mem', help='Memory request, e.g. 128G (default: min(128, 32*gpus)G)')
    parser.add_argument('--time', dest='time_limit', default='UNLIMITED',
                        help='Slurm time limit, e.g. UNLIMITED or 00:30:00 (default: UNLIMITED)')
    parser.add_argument('--idle-seconds', type=int, default=0,
                        help='Auto-exit after N idle seconds with no fallback (0 = stay alive, default 0)')
    parser.add_argument('--max-quota', type=int, default=5,
                        help='Concurrent GPU quota cap enforced at runtime (default 5; 8 only with deadline approval)')
    parser.add_argument('--fallback-script', help='Optional absolute path to a useful fallback shell script')
    parser.add_argument('--fallback-cwd', help='Working directory for fallback script (default: current directory)')
    parser.add_argument('--after', help='Wait for this Slurm job ID to finish (afterany) before starting (for rotation)')
    parser.add_argument('--base-dir', default=str(DEFAULT_BASE_DIR), help='Root folder for session directories')
    parser.add_argument('--force-new', action='store_true', help='Do not reuse an existing matching session')
    parser.add_argument('--dry-run', action='store_true', help='Print planned config without submitting')
    args = parser.parse_args(argv)

    config = plan(args)
    if args.fallback_script:
        fb_path = Path(args.fallback_script).resolve()
        if not fb_path.is_file():
            raise FileNotFoundError(f'Fallback script not found: {fb_path}')
        config['fallback_script'] = str(fb_path)
        config['fallback_cwd'] = str(Path(args.fallback_cwd).resolve()) if args.fallback_cwd else os.getcwd()

    if args.dry_run:
        print(json.dumps(config, indent=2))
        return 0

    if not shutil.which('sbatch') or not shutil.which('squeue'):
        raise RuntimeError(
            'Slurm tools (sbatch/squeue) not found in PATH. Run on the CCDS login node after:\n'
            '  source /etc/profile.d/modules.sh && module load slurm/slurm/24.11'
        )

    user = getpass.getuser()
    base = Path(args.base_dir).expanduser().resolve()
    base.mkdir(parents=True, exist_ok=True)

    with (base / '.submit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)

        if not args.force_new and not args.after:
            reused = find_reusable_session(user, config)
            if reused is not None:
                if reused.get('directory') and Path(reused['directory']).is_dir():
                    update_current_link(base, Path(reused['directory']))
                print(json.dumps(reused, indent=2))
                return 0

        currently_running = running_gpu_total(user)
        if not args.after and (currently_running + config['gpus'] > config['max_quota']):
            print(
                f'WARNING: {currently_running} GPUs are already RUNNING for {user}; '
                f'adding {config["gpus"]} would exceed max_quota={config["max_quota"]}. '
                f'Pending jobs do not count, but the runtime controller will abort if quota is exceeded on start.',
                file=sys.stderr,
            )

        root = base / ('run-' + datetime.now().strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:8])
        root.mkdir(parents=True)
        for sub in ('queue', 'scripts', 'runs'):
            (root / sub).mkdir()

        script_dir = Path(__file__).resolve().parent
        for source, deployed in (
            ('gpu_session.py', 'experiment_runner.py'),
            ('gpu_session.sbatch', 'experiment_runner.sbatch'),
        ):
            src_path = script_dir / source
            if not src_path.is_file():
                raise FileNotFoundError(f'Missing companion script: {src_path}')
            shutil.copy2(src_path, root / deployed)

        if args.fallback_script:
            fallback_cfg = {
                'script': config['fallback_script'],
                'cwd': config['fallback_cwd'],
                'env': {},
                'silent': True,
                'min_gpus': 1,
                'restart_delay_sec': 10,
                'updated_at': datetime.now().isoformat(timespec='seconds'),
            }
            (root / 'fallback.json').write_text(json.dumps(fallback_cfg, indent=2) + '\n')

        env = dict(
            os.environ,
            SESSION_DIR=str(root),
            SESSION_GPU_COUNT=str(config['gpus']),
            SESSION_GPU_MODEL=config['model'],
            SESSION_IDLE_SECONDS=str(config['idle_seconds']),
            SESSION_MAX_QUOTA=str(config['max_quota']),
            SESSION_CPUS=str(config['cpus']),
            SESSION_SCRIPT_ORIGIN=str(script_dir),
        )
        cmd = build_sbatch_command(config, root)
        record = dict(
            config,
            account=user,
            directory=str(root),
            base_dir=str(base),
            script_origin=str(script_dir),
            command=cmd,
            submitted_at=datetime.now().isoformat(timespec='seconds'),
        )
        (root / 'submission-attempt.json').write_text(json.dumps(record, indent=2) + '\n')
        job = sp.check_output(cmd, env=env, cwd=root, text=True, timeout=30).strip().split(';')[0]
        record['job_id'] = job
        (root / 'submission.json').write_text(json.dumps(record, indent=2) + '\n')
        update_current_link(base, root)
        print(json.dumps(record, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
