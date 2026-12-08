"""Download only the unmodified BERT4Rec checkpoint from the pinned starter."""
import hashlib
from pathlib import Path
from urllib.request import urlopen

URL = ('https://raw.githubusercontent.com/dslvt/7_recsys_hw/'
       '2a10eb72eecce481e973fd94186468c4e67b41b1/checkpoints/bert4rec.pt')
SHA256 = '242c26347f2866bf28e5fe7374e6c5068e48f68963e3a44cb1e0c26135301e29'


def main():
    target = Path(__file__).resolve().parent / 'checkpoints' / 'bert4rec.pt'
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == SHA256:
        print('BERT4Rec checkpoint is already present; SHA-256 verified.')
        return
    with urlopen(URL, timeout=60) as response:
        content = response.read(10_000_001)
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise ValueError('baseline checkpoint SHA-256 mismatch; refusing to write')
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = target.with_suffix('.tmp')
    stage.write_bytes(content)
    stage.replace(target)
    print('Downloaded original BERT4Rec checkpoint; SHA-256 verified.')


if __name__ == '__main__':
    main()
