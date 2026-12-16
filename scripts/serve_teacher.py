"""Run the SGLang teacher capture service and its Mooncake memory store."""

import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from common.config import load_config
from common.serving import command, stop_processes

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--config', type=Path, required=True, help='Target model configuration')
parser.add_argument('--initial-draft', type=Path, required=True, help='Draft checkpoint defining captured layers')
parser.add_argument('--gpus', required=True)
parser.add_argument('--output', type=Path, required=True, help='Service log directory')
parser.add_argument('--port', type=int, default=30000)
parser.add_argument('--store-port', type=int, default=50051)
parser.add_argument('--metadata-port', type=int, default=8080)
parser.add_argument('--tp-size', type=int, default=1)
parser.add_argument('--feature-memory-gib', type=int, default=8, help='Host memory reserved for captured features')
args = parser.parse_args()
ports = (args.port, args.store_port, args.metadata_port)
if len(set(ports)) != len(ports):
    parser.error('Teacher, store and metadata ports must be distinct')
for port in ports:
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', port))
cfg = load_config(args.config)
draft = json.loads((args.initial_draft/'config.json').read_text())
args.output.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpus, SPECFORGE_SPEC_CAPTURE='1',
    SGLANG_PLUGINS='specforge_spec_capture',
    MOONCAKE_MASTER_SERVER_ADDR=f'127.0.0.1:{args.store_port}',
    MOONCAKE_METADATA_SERVER=f'http://127.0.0.1:{args.metadata_port}/metadata',
    MOONCAKE_LOCAL_HOSTNAME='127.0.0.1', MOONCAKE_PROTOCOL='tcp', SGLANG_SPEC_CAPTURE_GPU_PUT='0',
    MOONCAKE_GLOBAL_SEGMENT_SIZE=str(args.feature_memory_gib*2**30), MOONCAKE_LOCAL_BUFFER_SIZE='0')
for key in ['HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy']:
    env.pop(key, None)
processes = []
logs = []


def start(command, name):
    log = (args.output/f'{name}.log').open('a')
    logs.append(log)
    process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
        start_new_session=True)
    processes.append(process)
    return process


def stop(*_):
    raise KeyboardInterrupt


signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
try:
    start([str(Path(sys.executable).parent/'mooncake_master'),
        '--enable-http-metadata-server=true', '--rpc_address=127.0.0.1',
        f'--rpc_port={args.store_port}', '--http_metadata_server_host=127.0.0.1',
        f'--http_metadata_server_port={args.metadata_port}'], 'mooncake')
    import httpx
    with httpx.Client(trust_env=False, timeout=2) as client:
        for _ in range(150):
            if processes[0].poll() is not None:
                raise RuntimeError(f'Mooncake exited; see {args.output}/mooncake.log')
            try:
                if client.get(f'http://127.0.0.1:{args.metadata_port}/metadata').status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(.2)
        else:
            raise TimeoutError('Mooncake metadata server did not start')
    cfg['server'].update(host='127.0.0.1', port=args.port, tp_size=args.tp_size,
        skip_tokenizer_init=True, chunked_prefill_size=-1, speculative_algorithm='DFLASH',
        enable_return_aux_hidden_states=True,
        return_aux_hidden_state_layer_ids=draft['dflash_config']['target_layer_ids'],
        return_hidden_states_mode='full')
    start(command(cfg), 'sglang')
    print(f'Teacher: http://127.0.0.1:{args.port}; logs: {args.output}', flush=True)
    while all(p.poll() is None for p in processes):
        time.sleep(1)
    raise RuntimeError(f'Teacher service exited; see {args.output}')
except KeyboardInterrupt:
    pass
finally:
    try:
        stop_processes(processes, timeout=20)
    finally:
        for log in logs:
            log.close()
