"""Extract causal five-lead radar features from all local IMS four-scan sequences."""
import csv
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'research/07-point')]
from PIL import UnidentifiedImageError
import predictors as p

LEADS = (5, 10, 15, 30, 60)
STEPS = tuple((10 + h) // 5 for h in LEADS)
HEADER = ('scan', 'horizon', 'growth', 'live', 'max5')


def inventory():
    paths = defaultdict(set)
    counts = Counter()
    for folder, dirs, files in os.walk(ROOT):
        dirs[:] = sorted(d for d in dirs if d not in ('.git', '__pycache__'))
        for name in files:
            if re.fullmatch(r'\d{12}\.png', name):
                path = Path(folder, name)
                if not path.is_file():
                    counts['broken_links'] += 1
                    continue
                paths[name[:12]].add(path.resolve())
                counts['image_paths'] += 1
    images = {}
    conflicts = []
    png = b"\x89PNG\r\n\x1a\n"
    for stamp, copies in sorted(paths.items()):
        valid = []
        for path in sorted(copies):
            with path.open('rb') as stream:
                if stream.read(8) == png:
                    valid.append(path)
                else:
                    counts['non_png_objects'] += 1
        if len(valid) > 1 and len({hashlib.sha256(f.read_bytes()).digest() for f in valid}) > 1:
            counts['stamps_with_distinct_png_bytes'] += 1
            candidates = [(path, checked_frame(path)) for path in valid]
            supported = [(path, fields) for path, fields in candidates if fields is not None]
            if not supported:
                continue
            # Different encodings can share the exact physical fields consumed by the model.
            reference = supported[0][1]
            if any(not all(p.np.array_equal(x,y) for x,y in zip(reference,fields))
                   for _,fields in supported[1:]):
                conflicts.append(stamp)
                continue
            valid = [path for path,_ in supported]
        if valid:
            images[stamp] = valid[0]
    return images, conflicts, counts


def checked_frame(path):
    try:
        return p.radar_image(path)
    except (UnidentifiedImageError, OSError) as err:
        if not Path(path).is_file():
            raise
        # Pillow reports truncated-but-named radar products with OSError.
        if isinstance(err, UnidentifiedImageError) or 'truncated' in str(err).lower():
            return None
        raise


def old_features():
    out = {}
    sources = {}
    research = ROOT/'research'
    paths = [*sorted((research/'07-point').glob('*features.csv.gz')),
             *sorted((research/'21-long').glob('*-raw.csv.gz')),
             research/'08-point/panel.csv.gz', research/'08-point/cache/half-hour-panel.csv.gz',
             research/'08-point/new-epoch.csv.gz']
    if (HERE/'radar.csv.gz').is_file():
        paths.append(HERE/'radar.csv.gz')
    for path in paths:
        with gzip.open(path, 'rt') as f:
            for row in csv.DictReader(f):
                if ('supported' in row and row['supported'] != '1') or ('age' in row and row['age'] != '10'):
                    continue
                lead = int(row['horizon']) if 'horizon' in row else int(row['scan_lead'])-10
                if lead not in LEADS:
                    continue
                scan = row['scan']
                values = tuple(float(row[k]) for k in HEADER[2:])
                if not all(math.isfinite(v) and 0<=v<=1 for v in values):
                    raise ValueError(f'Invalid archived feature at {path}: {scan} +{lead}')
                origin = out.setdefault(scan, {})
                if lead in origin:
                    if any(abs(a-b)>2e-6 for a,b in zip(origin[lead],values)):
                        raise ValueError(f'Inconsistent archived feature at {path}: {scan} +{lead}')
                else:
                    origin[lead] = values
                    sources[scan,lead] = str(path.relative_to(ROOT))
    return out, sources



def extract(job):
    scan, paths = job
    frames = [checked_frame(path) for path in paths]
    if any(f is None for f in frames):
        return scan, None
    if not any(f[0].any() for f in frames[-2:]):
        # Both the advected current echo and the error in projecting the previous echo vanish.
        return scan, [(0., 0., 0.)] * len(LEADS)
    fields = p.features(frames, STEPS)
    values = []
    for i in range(len(STEPS)):
        combined = fields['combined'][i]
        values.append((float(combined[p.Y,p.X]),float(fields['live'][i,p.Y,p.X]),
                       float(combined[p.Y-2:p.Y+3,p.X-2:p.X+3].max())))
    return scan, values


def single_thread():
    p.cv2.setNumThreads(1)


def write_table(results):
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        dest = Path(temp)/'radar.csv.gz'
        with gzip.open(dest,'wt',newline='') as f:
            writer = csv.writer(f)
            writer.writerow(HEADER)
            for scan in sorted(results):
                for horizon, values in sorted(results[scan].items()):
                    writer.writerow((scan,horizon,*values))
        dest.replace(HERE/dest.name)


def run():
    images, conflicts, counts = inventory()
    cached, sources = old_features()
    conflicts_set = set(conflicts)
    results = {}
    jobs = []
    for scan in images:
        stamps = p.input_stamps(scan)
        if not stamps:
            counts['ambiguous_clock'] += 1
        elif not all(k in images for k in stamps):
            counts['incomplete_sequences'] += 1
        elif scan in cached and len(cached[scan]) == len(LEADS):
            results[scan] = cached[scan]
            counts['reused_scans'] += 1
        else:
            jobs.append((scan, tuple(images[k] for k in stamps)))
    print('Unique frames',len(images),'cached origins',len(results),'new origins',len(jobs),flush=True)
    with ProcessPoolExecutor(max_workers=9,initializer=single_thread) as pool:
        for i,(scan,values) in enumerate(pool.map(extract,jobs,chunksize=48),1):
            if values is None:
                counts['unsupported_sequences'] += 1
            else:
                results[scan] = dict(zip(LEADS,values,strict=True))
            if i % 5000 == 0:
                write_table(results)
                print(i,'/',len(jobs),flush=True)
    feature_only = Counter()
    for scan, by_lead in cached.items():
        if scan in results:
            continue
        stamps = p.input_stamps(scan)
        if not stamps or conflicts_set.intersection(stamps):
            continue
        results[scan] = by_lead
        for lead in by_lead:
            feature_only[sources[scan,lead]] += 1
    counts['feature_only_forecasts'] = sum(feature_only.values())
    write_table(results)
    counts.update(unique_nonconflicting_frames=len(images), usable_forecast_origins=len(results))
    report = dict(counts=counts, feature_only_by_source=feature_only, conflicting_frame_stamps=conflicts, files_range=[min(images),max(images)],
                  local_scan_range=[min(results),max(results)], origins_by_month=Counter(k[:6] for k in results))
    (HERE/'radar-inventory.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(counts),flush=True)


if __name__ == '__main__':
    run()
