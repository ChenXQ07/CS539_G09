"""Download the trained weights from the GitHub release of the team repository.

    python download_weights.py            the four files the pipeline needs (about 330 MB)
    python download_weights.py --all      also the ResNet and ViT comparison models (about 505 MB more)

Each file is placed where the pipeline expects it and checked against its SHA-256 sum; a file
that is already present and correct is kept. --base-url fetches the same file names from another
location (a folder URL ending in "/", or a local folder).
"""
import argparse
import hashlib
import os
import shutil
import urllib.request

BASE_URL = 'https://github.com/ChenXQ07/CS539_G09/releases/download/final-weights/'
ROOT = os.path.dirname(os.path.abspath(__file__))

# file name -> (folder inside the repository, SHA-256)
PIPELINE = {
    'UNetformer_Vaihingen_g09_best.pth': ('outputs/p2/weights', '8962e9ef5f6672fee39d896019e60da049366df89ccd6e64876c82373b838356'),
    'error_cnn_seed0.pth': ('outputs/p3', 'e8850e5a3d11769b33146d92db109ba339abd45d2f7dfc33ccf95d4f63626f43'),
    'error_cnn_seed1.pth': ('outputs/p3', '5e2f1ca91b24a22b19af47220f4e1b203903b9e2dfdf0207da032824ca04c24a'),
    'error_cnn_seed2.pth': ('outputs/p3', '90ecee8374e52193b1bc07c1399fb9112c3e177074f3b45237465c8100cf8ae0'),
}
COMPARISON = {
    'ResNet_Vaihingen_g09_best.pth': ('outputs/p2/weights', 'e3182ea63cb3c695d009cb9f64a5faa1859f242da058e6dbd6556d25ddd68b93'),
    'ViT_Vaihingen_g09_best.pth': ('outputs/p2/weights', '2996a062b62d3f2f0dc6c7428319d2aec82b7b9b755379b8c7bca45bbfa1cbbf'),
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def fetch(source, target):
    """Copy a local file or download a URL to target (written to a temporary name first)."""
    part = target + '.part'
    if os.path.isfile(source):
        shutil.copyfile(source, part)
    else:
        with urllib.request.urlopen(source) as response, open(part, 'wb') as f:
            shutil.copyfileobj(response, f, 1 << 20)
    os.replace(part, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--all', action='store_true', help='also fetch the ResNet and ViT comparison models')
    parser.add_argument('--base-url', default=BASE_URL, help='folder URL or local folder that holds the files')
    args = parser.parse_args()
    local = os.path.isdir(args.base_url)
    files = dict(PIPELINE, **COMPARISON) if args.all else PIPELINE
    for name, (folder, expected) in files.items():
        target = os.path.join(ROOT, folder, name)
        if os.path.isfile(target) and sha256(target) == expected:
            print('ok       {}/{}'.format(folder, name))
            continue
        os.makedirs(os.path.dirname(target), exist_ok=True)
        source = os.path.join(args.base_url, name) if local else args.base_url.rstrip('/') + '/' + name
        print('fetching {}'.format(source))
        try:
            fetch(source, target)
        except (OSError, ValueError) as error:   # URLError and HTTPError are OSErrors
            if os.path.isfile(target + '.part'):
                os.remove(target + '.part')
            raise SystemExit('could not fetch {}: {}\nDownload the file by hand and put it in {}/'.format(
                name, error, folder))
        actual = sha256(target)
        if actual != expected:
            os.remove(target)
            raise SystemExit('checksum mismatch for {}: expected {}, got {}'.format(name, expected, actual))
        print('ok       {}/{}'.format(folder, name))


if __name__ == '__main__':
    main()
