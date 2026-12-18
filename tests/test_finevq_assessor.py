"""Offline FineVQ contract tests: no upstream repository, checkpoint or GPU required."""
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

from baseline.agents.assessor import Assessor
from baseline.agents import finevq
from baseline.agents.finevq_runtime import prepare_inputs, load_components
from baseline.config import load_config, PROJECT_ROOT


@pytest.fixture
def assets(tmp_path):
    source, model = tmp_path / 'source', tmp_path / 'model'
    for name in ('internvl/model/internvl_chat_infer/modeling_internvl_chat.py',
                 'internvl/model/internvl_chat_infer/configuration_internvl_chat.py',
                 'internvl/train/dataset.py', 'internvl/train/constants.py'):
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    model.mkdir()
    config = dict(architectures=['InternVLChatModel'], force_image_size=448,
                  llm_config=dict(architectures=['InternLM2ForCausalLM']))
    (model / 'config.json').write_text(json.dumps(config))
    weights = {prefix + 'test': 'shard.safetensors' for prefix in finevq._COMPONENTS}
    weights.update({f'mlpscore.fc{i}.{part}': 'shard.safetensors'
                    for i in range(1, 6) for part in ('weight', 'bias')})
    (model / 'model.safetensors.index.json').write_text(json.dumps(dict(weight_map=weights)))
    (model / 'shard.safetensors').write_bytes(b'metadata-only fixture; not real weights')
    for name in ('tokenizer_config.json', 'tokenizer.model'):
        (model / name).write_text('{}')
    return dict(repo_path=str(source), model_path=str(model), python=sys.executable)


def test_assessor_rgb_sampling_and_global_metadata():
    frames = [np.full((4, 6, 3), [i, 20, 90], np.uint8) for i in range(3)]
    seen = []
    assessor = Assessor({'type': 'finevq_local'}, predictor=lambda *args: seen.append(args) or 112.)
    result = assessor.assess(frames, focus='denoising')
    assert result['raw_score'] == 112 and result['quality_0_100'] == 100
    assert result['backend'] == 'finevq' and not result['focus_conditioned']
    assert result['spatial_frame_indices'] == [0, 0, 0, 1, 1, 1, 2, 2]
    assert result['motion_frame_count'] == 3 and result['motion_sample_count'] == 32
    assert len(seen[0][0]) == 8 and len(seen[0][1]) == 3
    assert seen[0][0][0][0, 0].tolist() == [90, 20, 0]
    assert seen[0][2] == 'denoising' and assessor.backend is None
    assert finevq.frame_indices(1) == [0] * 8


@pytest.mark.parametrize('score', [True, float('nan'), float('inf'), '80', [80]])
def test_invalid_score(score):
    assessor = Assessor({'type': 'finevq_local'}, predictor=lambda *a: score)
    with pytest.raises(ValueError, match='finite scalar'):
        assessor.assess([np.zeros((4, 4, 3), np.uint8)])
    assert assessor.last_assessment is None


def test_overlay_is_independent_and_default_unchanged():
    default = load_config(PROJECT_ROOT / 'configs/baseline_p0.yaml')
    selected = load_config(PROJECT_ROOT / 'configs/baseline_p0.yaml',
                           assessor_path=PROJECT_ROOT / 'configs/assessor_finevq.yaml')
    assert default['agents']['assessor']['type'] == 'internlm_local'
    cfg = selected['agents']['assessor']
    assert cfg['type'] == 'finevq_local' and 'regression_checkpoint' not in cfg
    assert cfg['repo_path'] == str(PROJECT_ROOT / 'external/FineVQ')
    assert selected['agents']['identifier'] == default['agents']['identifier']


def test_preflight_and_missing_assets(assets, tmp_path):
    assert all(r['status'] == 'available' for r in finevq.asset_report(assets))
    cfg = dict(repo_path=str(tmp_path / 'absent'), model_path=str(tmp_path / 'absent'),
               python=str(tmp_path / 'absent_python'))
    with pytest.raises(FileNotFoundError, match='repo_path.*python.*model_path'):
        finevq.LocalFineVQBackend(cfg)


@pytest.mark.parametrize('damage', ['head', 'shard', 'traversal', 'invalid_config', 'invalid_map'])
def test_corrupt_snapshot_rejected(assets, damage):
    model = Path(assets['model_path'])
    path = model / 'model.safetensors.index.json'
    index = json.loads(path.read_text())
    if damage == 'head':
        del index['weight_map']['mlpscore.fc5.bias']
    elif damage == 'shard':
        (model / 'shard.safetensors').unlink()
    elif damage == 'traversal':
        (model.parent / 'outside.safetensors').write_bytes(b'x')
        index['weight_map']['mlpscore.fc5.bias'] = '../outside.safetensors'
    elif damage == 'invalid_config':
        (model / 'config.json').write_text('[]')
    else:
        index['weight_map'] = {'bad': 5}
    path.write_text(json.dumps(index))
    assert finevq.asset_report(assets)[-1]['status'] == 'unavailable'
    with pytest.raises(FileNotFoundError):
        finevq.require_assets(assets)


class FakeDataset:
    """Capture the exact upstream API call without importing upstream deps."""
    def __init__(self, damage=None):
        self.damage, self.calls = damage, []

    def build_transform(self, **kwargs):
        assert kwargs == dict(is_train=False, input_size=448, pad2square=False,
                              normalize_type='imagenet')
        return lambda image: torch.tensor(np.array(image).copy()).permute(2, 0, 1).float()

    def dynamic_preprocess(self, image, **kwargs):
        assert kwargs == dict(image_size=448, use_thumbnail=True, max_num=1)
        return [image]

    def preprocess_internlm(self, template, sources, tokenizer, counts, **kwargs):
        self.calls.append((template, sources, counts, kwargs))
        ids = torch.tensor([[7] * sum(counts) + [1, 2, 3, 4, 5]])
        labels, mask = ids.clone(), torch.ones_like(ids, dtype=torch.bool)
        if self.damage == 'tokens': ids[0, 0] = 0
        if self.damage == 'padding': mask[0, -1] = False
        if self.damage == 'labels': labels.fill_(-100)
        return dict(input_ids=ids, labels=labels, attention_mask=mask)


def test_exact_preprocessing_contract():
    dataset = FakeDataset()
    frames = np.stack([np.full((2, 3, 3), i, np.uint8) for i in range(3)])
    inputs = prepare_inputs(frames, SimpleNamespace(num_image_token=2, img_context_token_id=7),
                            SimpleNamespace(model_max_length=4096), dataset, None, {})
    assert inputs['pixel_values'].shape == (8, 3, 2, 3)
    assert inputs['pixel_values2'].shape == (32, 3, 2, 3)
    assert inputs['pixel_values'][:, 0, 0, 0].tolist() == [0, 0, 0, 1, 1, 1, 2, 2]
    assert inputs['image_flags'].tolist() == [1] * 8
    template, sources, counts, kwargs = dataset.calls[0]
    assert template == 'internlm2-chat' and counts == [2] * 8 + [1]
    assert kwargs == dict(group_by_length=True, ds_name='finevq_local', num_image=9)
    assert sources == [[{'from': 'human', 'value': '\n'.join(
        f'Frame{i}: <image>' for i in range(1, 9)) +
        '\nMotion Feature: <image>How would you rate the overall quality of this video?'},
        {'from': 'ai', 'value': 'The overall quality of the video is excellent.'}]]


@pytest.mark.parametrize('damage', ['tokens', 'padding', 'labels'])
def test_tokenization_failure_rejected(damage):
    with pytest.raises(ValueError):
        prepare_inputs([np.zeros((2, 3, 3), np.uint8)],
                       SimpleNamespace(num_image_token=2, img_context_token_id=7),
                       SimpleNamespace(model_max_length=4096), FakeDataset(damage), None, {})


@pytest.mark.parametrize('missing_head', [False, True])
def test_official_loader_offline_and_strict(assets, monkeypatch, missing_head):
    source = Path(assets['repo_path'])
    module = ModuleType('internvl.model.internvl_chat_infer.modeling_internvl_chat')
    module.__file__ = str(source / 'internvl/model/internvl_chat_infer/modeling_internvl_chat.py')
    calls = []
    def factory(*args, **kwargs):
        calls.append(kwargs)
        assert kwargs['local_files_only'] and kwargs['use_safetensors']
        assert kwargs['output_loading_info'] and not kwargs['use_flash_attn']
        module.slowfast_r50(pretrained=True)
        with pytest.raises(RuntimeError, match='offline'):
            torch.hub.download_url_to_file('https://example.invalid/weights', 'unused')
        return SimpleNamespace(to=lambda **k: SimpleNamespace(eval=lambda: 'loaded-model')), {
            'missing_keys': ['mlpscore.fc1.weight'] if missing_head else []}
    def slowfast(**kwargs):
        assert kwargs == {'pretrained': False}
    module.slowfast_r50 = slowfast
    module.InternVLChatConfig = SimpleNamespace(from_pretrained=lambda *a, **k: SimpleNamespace())
    module.InternVLChatModel = SimpleNamespace(from_pretrained=factory)
    tokenizer = SimpleNamespace(unk_token_id=0, convert_tokens_to_ids=lambda s: 7)
    transformers = ModuleType('transformers')
    transformers.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *a, **k: tokenizer)
    monkeypatch.setitem(sys.modules, 'transformers', transformers)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setitem(sys.modules, 'internvl.train.dataset', ModuleType('internvl.train.dataset'))
    constants = ModuleType('internvl.train.constants')
    constants.IMG_CONTEXT_TOKEN = '<IMG_CONTEXT>'
    monkeypatch.setitem(sys.modules, constants.__name__, constants)
    # load_components mutates sys.path; restore after this isolated-loader test.
    monkeypatch.setattr(sys, 'path', list(sys.path))
    if missing_head:
        with pytest.raises(RuntimeError, match='refusing untrained'):
            load_components({**assets, 'device': 'cpu', 'dtype': 'float32'})
    else:
        assert load_components({**assets, 'device': 'cpu', 'dtype': 'float32'})[0] == 'loaded-model'
    assert len(calls) == 1 and module.slowfast_r50 is slowfast


@pytest.fixture
def fake_worker(tmp_path, monkeypatch):
    path = tmp_path / 'worker.py'
    path.write_text('''import json, os, sys, time
import numpy as np
for count, line in enumerate(sys.stdin, 1):
    assert os.environ['HF_HUB_OFFLINE'] == '1'
    frames = np.load(json.loads(line)['frames'], allow_pickle=False)
    value = int(frames[0, 0, 0, 0])
    if value == 255:
        print(json.dumps({'error': 'test inference failure'}), flush=True)
    elif value == 254:
        time.sleep(10)
    else:
        print(json.dumps({'score': float(frames.mean()) + count}), flush=True)
''')
    monkeypatch.setattr(finevq, 'WORKER', path)
    return path


def test_persistent_worker_reuse_error_restart_and_cleanup(assets, fake_worker):
    backend = finevq.LocalFineVQBackend(assets)
    frames = [np.full((2, 3, 3), 10, np.uint8)]
    try:
        assert backend.predict([], frames, '') == 11
        process, root = backend._process, Path(backend._temp.name)
        assert backend.predict([], frames, 'dehazing') == 12
        assert backend._process is process
        with pytest.raises(RuntimeError, match='test inference failure'):
            backend.predict([], [np.full((2, 3, 3), 255, np.uint8)], '')
        assert process.poll() is not None and not root.exists()
        assert backend._process is None
        assert backend.predict([], frames, '') == 11
    finally:
        process = backend._process
        backend.close()
    assert process.poll() is not None and backend._temp is None


def test_worker_timeout_stops_process(assets, fake_worker):
    backend = finevq.LocalFineVQBackend({**assets, 'timeout': 2})
    try:
        # Start the worker first, so the timeout tests inference rather than numpy import.
        backend.predict([], [np.zeros((2, 3, 3), np.uint8)], '')
        process = backend._process
        backend.timeout = .05
        with pytest.raises(TimeoutError, match='exceeded'):
            backend.predict([], [np.full((2, 3, 3), 254, np.uint8)], '')
        assert process.poll() is not None and backend._process is None
    finally:
        backend.close()
