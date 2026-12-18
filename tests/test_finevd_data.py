import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location('prepare_finevd', Path(__file__).resolve().parents[1] / 'scripts/data/prepare_finevd_data.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

HEADER = 'video_name,color,noise,artifact,blur,temporal,overall\n'


def test_raw_overall_and_dimension_preservation():
    rows = module.parse_labels(HEADER + 'one.mp4,1,2,3,4,5,3\n')
    assert rows[0]['mos'] == 50
    assert rows[0]['mos_original'] == 3
    assert rows[0]['mos_dimensions_original']['temporal'] == 5
    assert 'focus' not in rows[0]


@pytest.mark.parametrize('line', [
    '../one.mp4,1,2,3,4,5,3',
    'one.mp4,1,2,3,4,5,nan',
    'one.mp4,1,2,3,4,5,100',
    'one.mp4,1,2,3,4,5,3\none.mp4,1,2,3,4,5,3',
])
def test_invalid_raw_labels(line):
    with pytest.raises(ValueError):
        module.parse_labels(HEADER + line + '\n')


def test_prepare_archive_full_decode_and_dataset_loading(tmp_path):
    import cv2
    import json
    import numpy as np
    import zipfile
    from baseline.training.assessor import MOSDataset
    for name, color in [('one.mp4', 20), ('two.mp4', 180)]:
        writer = cv2.VideoWriter(str(tmp_path / name), cv2.VideoWriter_fourcc(*'mp4v'), 24, (16, 16))
        assert writer.isOpened()
        for _ in range(3):
            writer.write(np.full((16, 16, 3), color, dtype=np.uint8))
        writer.release()
    with zipfile.ZipFile(tmp_path / 'FineVD.zip', 'w') as z:
        z.writestr('FineVD/MOS_train.csv', HEADER + 'one.mp4,1,2,3,4,5,3\ncopy.mp4,1,2,3,4,5,4\n')
        z.writestr('FineVD/MOS_val.csv', HEADER + 'two.mp4,1,2,3,4,5,4\n')
    with zipfile.ZipFile(tmp_path / 'videos_all.zip', 'w') as z:
        for name in ['one.mp4', 'two.mp4']:
            z.write(tmp_path / name, 'videos_all_videos/' + name)
        z.write(tmp_path / 'two.mp4', 'videos_all_videos/copy.mp4')
    output = module.prepare(tmp_path, tmp_path / 'manifests', workers=1)
    report = json.loads((output / 'provenance.json').read_text())
    assert report['ready'] and report['full_decode']
    assert report['counts'] == {'train': 1, 'val': 1}
    assert report['excluded_train_validation_duplicates'][0]['filename'] == 'copy.mp4'
    data = MOSDataset(output / 'train.jsonl')
    assert data[0]['mos'] == 50 and len(data[0]['frames']) == 3
    with pytest.raises(FileExistsError):
        module.prepare(tmp_path, output)


def test_video_reader_falls_back_when_opencv_silently_returns_black(tmp_path, monkeypatch):
    import cv2
    import numpy as np
    from baseline.video_io import read_video
    path = tmp_path / 'actual.mp4'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 24, (16, 16))
    assert writer.isOpened()
    for _ in range(3):
        writer.write(np.full((16, 16, 3), 180, dtype=np.uint8))
    writer.release()
    class BrokenCapture:
        def isOpened(self): return True
        def get(self, key): return 24
        def read(self): return True, np.zeros((16, 16, 3), dtype=np.uint8)
        def release(self): pass
    monkeypatch.setattr(cv2, 'VideoCapture', lambda *_: BrokenCapture())
    frames, fps = read_video(path)
    assert len(frames) == 3 and fps == 24
    assert frames[0].mean() > 100


def test_interlaced_metadata_bypasses_opencv(tmp_path, monkeypatch):
    import av
    import cv2
    import numpy as np
    from types import SimpleNamespace
    from baseline.video_io import read_video
    path = tmp_path / 'interlaced.mp4'
    path.touch()
    class Container:
        streams = SimpleNamespace(video=[SimpleNamespace(thread_count=0, average_rate=24)])
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def decode(self, _):
            return iter([SimpleNamespace(interlaced_frame=True,
                to_ndarray=lambda **_: np.full((8, 8, 3), 90, np.uint8))] * 3)
    monkeypatch.setattr(av, 'open', lambda *_, **__: Container())
    def broken_opencv(*_):
        raise AssertionError('Interlaced input must bypass OpenCV')
    monkeypatch.setattr(cv2, 'VideoCapture', broken_opencv)
    frames, fps = read_video(path)
    assert len(frames) == 3 and fps == 24 and frames[0].mean() == 90
