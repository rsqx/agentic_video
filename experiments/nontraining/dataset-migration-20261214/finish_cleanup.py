from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
import subprocess
from time import monotonic

workspace = Path("/data1/rrj/code/agentic_video")
source = workspace / "data/benchmark"
target = Path("/data0/rrj/datasets")
staging = target / ".moavd-reds-migration-20261211"
receipt = workspace / "experiments/nontraining/dataset-migration-20261214/receipt.json"
spec = {
 "moavd-inspired-reds-v1": {
  "manifest.jsonl": (568,"2e5bf3970655ce6c78b352a8cc5c8eaabc1716daaf879cd6225ea20f4a53a611"),
  "test_same_geometry.jsonl": (222,"5b42dc48cfa34068ade9fae82bb6617d7e64e9152d04705b8852a1b7706d25e9")},
 "moavd-inspired-reds-temporal-v1": {
  "manifest.jsonl":(441,"bfbfd178c98cb423aebc9643b0af97c76384a4a327aaa1f60a2a03452073ccc6"),
  "test.jsonl":(400,"f848da37e859a8d3de11c1f202cb236d8ff63145c4e4bc048625d5cae3d6ea4f"),
  "test_constant_controls.jsonl":(27,"943271083c8434ea9c55be2a1757db75a4d1bea20a9a7dc72c2bf828152680e0"),
  "test_same_geometry.jsonl":(222,"22f5c5861d3e933786dd494e34f1334bf0e16ba8171c7bf39b00b3e266f149b1"),
  "val.jsonl":(41,"16019afa1996f9720a77823cd036bf28b90d40c3fc20146cf5ff20ead192ba77")}
}
def check():
    manifests, media = {}, {}
    for name, expected in spec.items():
        assert (source/name/"clips").is_symlink()
        assert (source/name/"clips").resolve(strict=True) == target/name/"clips"
        assert (target/name).resolve(strict=True) == target/name
        for filename,(count, digest) in expected.items():
            original=(source/name/filename).read_bytes()
            copied=(target/name/filename).read_bytes()
            assert original == copied and sha256(copied).hexdigest() == digest
            rows=[json.loads(line) for line in copied.splitlines() if line.strip()]
            assert len(rows) == count
            manifests[f"{name}/{filename}"]={"rows":count,"sha256":digest}
            for row in rows:
                for field, count_field in (("input","frame_count"),("gt","gt_frame_count"),("full_gt","full_gt_frame_count")):
                    if not row.get(field):
                        continue
                    relative=Path(row[field])
                    assert not relative.is_absolute()
                    actual=(source/name/relative).resolve(strict=True)
                    assert actual.is_dir() and actual.is_relative_to(target)
                    assert actual == (target/name/relative).resolve(strict=True)
                    if row.get(count_field) is not None:
                        frame_count=row[count_field]
                        assert media.setdefault(str(actual),frame_count) == frame_count
    for path,count in media.items():
        assert sum(1 for p in Path(path).iterdir() if p.suffix==".png") == count
    return manifests,len(media)

manifests,media_count=check()
backups, tasks=[],[]
file_count=0
blocks=0
for name in spec:
    backup=source/name/".clips-before-migration-20261211"
    assert not backup.is_symlink()
    if not backup.exists():
        continue
    assert backup.is_dir() and backup.stat().st_dev == source.stat().st_dev
    for directory,folders,files in os.walk(backup):
        for filename in folders+files:
            original=Path(directory)/filename
            destination=target/name/"clips"/original.relative_to(backup)
            before=original.lstat()
            after=destination.lstat()
            assert not original.is_symlink() and not destination.is_symlink()
            assert stat.S_IFMT(before.st_mode)==stat.S_IFMT(after.st_mode)
            if stat.S_ISREG(before.st_mode):
                assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns), original
                file_count+=1
                blocks+=before.st_blocks*512
            else:
                assert stat.S_ISDIR(before.st_mode)
    backups.append(backup)
    for child in backup.iterdir():
        assert child.is_dir() and not child.is_symlink()
        tasks.append(child)
assert not staging.is_symlink()
if staging.exists():
    assert staging.is_dir() and not any(staging.iterdir())
receipt.parent.mkdir(parents=True,exist_ok=True)
result={"status":"verified_before_cleanup","manifests":manifests,"media_directories":media_count,
        "remaining_source_files":file_count,"remaining_source_allocated_bytes":blocks,
        "source_directories":len(tasks),"targets":[str(target/name) for name in spec]}
receipt.write_text(json.dumps(result,indent=2)+"\n")
print(f"Verified 7 manifests; {media_count} media directories. Deleting {file_count} old files in {len(tasks)} source directories.",flush=True)
def remove(path):
    assert path.parent in backups and not path.is_symlink()
    subprocess.run(["/usr/bin/rm","-r","--one-file-system","--",str(path)],check=True)
    assert not path.exists() and not path.is_symlink()
last=monotonic()
with ThreadPoolExecutor(max_workers=16) as pool:
    for count,job in enumerate(as_completed([pool.submit(remove,path) for path in tasks]),1):
        job.result()
        if monotonic()-last>25 or count==len(tasks):
            print(f"Removed {count}/{len(tasks)} old source directories",flush=True)
            last=monotonic()
for backup in backups:
    backup.rmdir()
if staging.exists():
    staging.rmdir()
assert check()==(manifests,media_count)
for name in spec:
    assert not (source/name/".clips-before-migration-20261211").exists()
result["status"]="complete"
result["legacy_manifests_retained"]=True
receipt.write_text(json.dumps(result,indent=2)+"\n")
print("Completed migration cleanup and verification. Receipt:",receipt,flush=True)
