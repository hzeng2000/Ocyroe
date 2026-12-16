"""Launch and stop SGLang subprocesses."""

from contextlib import contextmanager, suppress
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

import httpx

from .config import ROOT
from ocyroe.io import write_json


def command(config):
    runtime = config.get('runtime', {})
    result = [sys.executable, '-m',
              runtime.get('module', 'sglang.launch_server')]
    for name, value in config['server'].items():
        flag = '--' + name.replace('_', '-')
        if isinstance(value, bool):
            if value:
                result.append(flag)
        elif isinstance(value, list):
            result.extend([flag, *map(str, value)])
        else:
            result.extend([flag, str(value)])
    return result


def environment(config, gpus):
    result = dict(os.environ, **{k: str(v) for k, v in config.get('environment', {}).items()})
    result.update(CUDA_VISIBLE_DEVICES=gpus, PYTHONUNBUFFERED='1')
    result['PYTHONPATH'] = os.pathsep.join(filter(None, (str(ROOT / 'src'), result.get('PYTHONPATH'))))
    for key in list(result):
        if key.lower().endswith('_proxy'):
            result.pop(key)
    return result


def stop_processes(processes, timeout=30):
    """Terminate whole process groups, including children of an exited parent."""
    previous = {sig: signal.signal(sig, signal.SIG_IGN) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        for process in reversed(processes):
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
        for process in reversed(processes):
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


@contextmanager
def serving(config, directory, gpus):
    settings = config['server']
    with socket.socket() as probe:
        if probe.connect_ex((settings['host'], settings['port'])) == 0:
            raise RuntimeError(f"Port already in use: {settings['port']}")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    argv = command(config)
    write_json(directory / 'launch.json', dict(command=argv, physical_gpus=gpus,
               environment=config.get('environment', {}), runtime=config.get('runtime', {})))
    with (directory / 'server.log').open('a') as log, httpx.Client(
            base_url=f"http://{settings['host']}:{settings['port']}", timeout=3600, trust_env=False) as client:
        process = subprocess.Popen(argv, cwd=ROOT, env=environment(config, gpus), stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            write_json(directory / 'pid.json', dict(pid=process.pid))
            deadline = time.monotonic() + config.get('runtime', {}).get('startup_timeout', 1800)
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f'SGLang exited {process.returncode}; see {directory}/server.log')
                try:
                    if client.get('/health', timeout=5).status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                if time.monotonic() >= deadline:
                    raise TimeoutError('SGLang startup timeout')
                time.sleep(2)
            endpoint = config.get('runtime', {}).get('server_info_endpoint', '/get_server_info')
            info = client.get(endpoint)
            info.raise_for_status()
            write_json(directory / 'server_info.json', info.json())
            yield client
        finally:
            stop_processes([process])
