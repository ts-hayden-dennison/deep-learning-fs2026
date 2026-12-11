"""Package ONLY the original SegFormer dataset and V2/V3 code for a Colab rerun.

Place in the root of deep-learning-fs2026 and run:
    python pack_segformer_v2_v3.py

Creates yaya_segformer_training.zip. Does not change project code or data.
"""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

ROOT = Path(__file__).resolve().parent
DEST = ROOT / 'yaya_segformer_training.zip'
FILES = [
    'src/yaya/dataset.py',
    'src/yaya/dataset_v3.py',
    'src/yaya/model.py',
    'src/yaya/model_v2.py',
    'src/yaya/model_v3.py',
    'src/yaya/train.py',
    'src/yaya/train_v2.py',
    'src/yaya/train_v3.py',
    'src/yaya/evaluate_segformer_f1_ce.py',
    'src/yaya/results/train.csv',
    'src/yaya/results/val.csv',
    'src/yaya/results/test.csv',
    'src/yaya/results/class_weights.npy',
]
FOLDERS = [
    'data/ImageData/6cm/Vis',
    'data/LabelData/6cm/Vis',
]


def main():
    missing = [f for f in FILES if not (ROOT / f).is_file()]
    if missing:
        raise SystemExit('Missing necessary source/data files:\n' + '\n'.join(missing))
    image_lists = [sorted((ROOT / folder).glob('*.png')) for folder in FOLDERS]
    for folder, images in zip(FOLDERS, image_lists):
        if not images:
            raise SystemExit(f'No PNG images in {ROOT / folder}')
        print(f'{folder}: {len(images):,} files', flush=True)
    if len(image_lists[0]) != len(image_lists[1]):
        raise SystemExit('Image and label mask counts do not match!')

    print(f'Creating {DEST.name} ...', flush=True)
    n = 0
    with ZipFile(DEST, 'w', allowZip64=True) as z:
        for rel in FILES:
            z.write(ROOT / rel, arcname=rel, compress_type=ZIP_DEFLATED)
        for images in image_lists:
            for f in images:
                z.write(f, arcname=f.relative_to(ROOT).as_posix(), compress_type=ZIP_STORED)
                n += 1
                if n % 3000 == 0:
                    print(f'  Added {n:,}/{sum(map(len, image_lists)):,} images', flush=True)

    print(f'DONE: {DEST} ({DEST.stat().st_size / (1024**3):.2f} GiB)')
    print('Upload this ONE zip to Google Drive > My Drive. It is NOT a trained model.')


if __name__ == '__main__':
    main()
