def sha(path):
    h=hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

MANIFEST_SHA256 = '1dbae6ac68b4f0b821d943841e2e86a27b7c74ba236b5253f7b4c84baedc05aa'
roots = [Path('/kaggle/input'), Path('artifacts/notebook_11')]
source_dir = None
asset_zip = None
# Accept extracted datasets; trust only the exact manifest shipped with notebook11.
for root in roots:
    if not root.exists():
        continue
    for candidate in root.rglob('manifest.json'):
        if candidate.is_file() and sha(candidate) == MANIFEST_SHA256:
            source_dir = candidate.parent
            break
    if source_dir is not None:
        break
if source_dir is not None:
    manifest = json.loads((source_dir / 'manifest.json').read_text())
    def read_asset(name):
        source = (source_dir / name).resolve()
        if not source.is_relative_to(source_dir.resolve()):
            raise ValueError('Unsafe source path: ' + name)
        return source.read_bytes()
else:
    # Also accept renamed or repacked ZIPs when their verified contents match.
    for root in roots:
        if not root.exists():
            continue
        for candidate in root.rglob('*.zip'):
            try:
                with zipfile.ZipFile(candidate) as z:
                    raw = z.read('manifest.json')
                if hashlib.sha256(raw).hexdigest() == MANIFEST_SHA256:
                    asset_zip = candidate
                    manifest = json.loads(raw)
                    break
            except (zipfile.BadZipFile, KeyError, OSError):
                continue
        if asset_zip is not None:
            break
    if asset_zip is None:
        raise FileNotFoundError('No matching notebook11 assets found. Expected the supplied ZIP or an extracted folder containing manifest.json, assets/ and runs/.')
    def read_asset(name):
        with zipfile.ZipFile(asset_zip) as z:
            return z.read(name)

# Validate the entire input before copying anything into the workspace.
for name, digest in manifest.items():
    target = (ROOT / name).resolve()
    if not target.is_relative_to(ROOT.resolve()):
        raise ValueError('Unsafe destination path: ' + name)
    data = read_asset(name)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError('Asset checksum mismatch: ' + name)
    if target.exists() and target.read_bytes() != data:
        raise ValueError('Existing input differs: ' + name)
for name in manifest:
    target = ROOT / name
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(read_asset(name))
print('Verified', len(manifest), 'files from', source_dir or asset_zip)

if RESUME_ZIP:
    with zipfile.ZipFile(RESUME_ZIP) as z:
        for entry in z.infolist():
            if not entry.filename.startswith('runs/') or entry.is_dir():continue
            target=(ROOT/entry.filename).resolve()
            assert target.is_relative_to(ROOT.resolve()) and (entry.external_attr>>16)&0o170000!=0o120000
            data=z.read(entry)
            if target.exists():assert target.read_bytes()==data, 'Resume conflicts with existing output: '+entry.filename
            else:target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
sys.path.insert(0,str(ASSETS))
from runner import Suite
import runner,finetune
suite=Suite(ROOT,ASSETS,SETTINGS)
(OUT/'asset_manifest.json').write_text(json.dumps(manifest,indent=2))
print('Verified source, saved models and previous diagnostic inputs.')
