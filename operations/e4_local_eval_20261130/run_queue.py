"""Evaluate archived final EMAs sequentially on the local GPU using frozen v3."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from evaluate import atomic, digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name, expected in json.loads((args.root / 'frozen_files.json').read_text()).items():
            assert digest(args.root / name) == expected, name
        state = dict(state='starting', pid=os.getpid(), started_at=time.time(),
                     protocol='seeded_fresh_scene_v3', planned_seeds=[1, 2],
                     completed_seeds=[], failed_seeds=[], child_pid=None)

        def update(**values):
            state.update(values, heartbeat=time.time())
            atomic(args.output / 'queue_status.json', state)
            lines = ['# Local RTX 5090 E4 evaluation', '',
                     'Protocol: seeded_fresh_scene_v3; 100 episodes/domain; 400 steps.',
                     '', 'State: ' + state['state'],
                     'Current seed: ' + str(state.get('current_seed')),
                     'Completed seeds: ' + str(state['completed_seeds']),
                     'Failed seeds: ' + str(state['failed_seeds'])]
            for seed in [1, 2]:
                path = args.output / f'equidiff_s{seed}/status.json'
                if path.exists():
                    item = json.loads(path.read_text())
                    lines.append(f"Seed {seed}: {item['state']}, "
                                 f"{item.get('episodes_completed', 0)}/300 episodes, "
                                 f"domain {item.get('domain')}; {item.get('error', '')}")
            (args.output / 'STATUS.md').write_text('\n'.join(lines) + '\n')

        update()
        for seed in [1, 2]:
            inputs = args.inputs / f'equidiff_s{seed}'
            output = args.output / f'equidiff_s{seed}'
            update(state='evaluating', current_seed=seed)
            try:
                assert not output.exists(), 'Use a fresh output directory; old evidence is retained'
                manifest = json.loads((inputs / 'manifest.json').read_text())
                assert manifest['method'] == 'equidiff' and manifest['training_seed'] == seed
                assert manifest['epoch'] == 500 and manifest['global_step'] == 112000
                assert digest(inputs / 'final_ema.pt') == manifest['weights_sha256']
                command = [sys.executable, '-u', str(args.root / 'evaluate.py'), 'suite',
                           '--upstream', str(args.upstream), '--config', str(inputs / 'config.yaml'),
                           '--weights', str(inputs / 'final_ema.pt'),
                           '--metadata-dir', str(inputs / 'metadata'),
                           '--training-seed', str(seed), '--output', str(output)]
                with (args.output / f'equidiff_s{seed}.log').open('x') as log:
                    child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                             stdin=subprocess.DEVNULL)
                    update(child_pid=child.pid)
                    while child.poll() is None:
                        update()
                        time.sleep(10)
                    assert child.returncode == 0, f'Evaluator exited {child.returncode}'
                result = json.loads((output / 'completed.json').read_text())
                assert result['state'] == 'complete' and result['episodes_completed'] == 300
                state['completed_seeds'].append(seed)
            except Exception as exc:
                state['failed_seeds'].append(seed)
                state.setdefault('errors', {})[str(seed)] = repr(exc)
            update(child_pid=None)
        summary = {}
        for seed in state['completed_seeds']:
            summary[str(seed)] = {}
            for domain in ['d0', 'd1', 'd2']:
                item = json.loads((args.output / f'equidiff_s{seed}' / domain / 'scores.json').read_text())
                summary[str(seed)][domain] = {key: item[key] for key in
                    ['successes', 'episodes', 'success_rate', 'weights_sha256', 'source_checkpoint_sha256']}
        final = 'complete' if not state['failed_seeds'] else 'failed'
        atomic(args.output / 'results.json', dict(state=final, method='equidiff',
            protocol=state['protocol'], seeds=summary, failed_seeds=state['failed_seeds'],
            scope='DP seeds 1 and 2 are not evaluated by this queue; do not claim a three-seed method comparison.'))
        update(state=final, completed_at=time.time())


if __name__ == '__main__':
    main()
