import json
from copy import deepcopy
import pytest
from scripts.analyze_results import ROOT, analyze, read_csv


@pytest.fixture(scope='module')
def data():
    summary = read_csv(ROOT / 'results/metrics/summary.csv')
    images = read_csv(ROOT / 'results/metrics/per_image.csv')
    run = json.loads((ROOT / 'results/logs/evaluation_run.json').read_text(encoding='utf-8'))
    return summary, images, run


def test_paired_coverage_and_manually_calculated_changes(data):
    comparison, pairs = analyze(*data)
    assert len(comparison) == len(pairs) == 15
    row = next(r for r in comparison if r['model'] == 'dav2_finetuned' and r['width'] == 640)
    assert row['mae_finetune_improvement'] == pytest.approx(0.5593372091012992 - 0.301978, abs=1e-5)
    assert row['absrel_finetune_improvement_pct'] == pytest.approx(48.07, abs=0.01)
    assert row['delta1_finetune_improvement_pp'] == pytest.approx(21.56, abs=0.01)
    assert row['mae_best_models'] == 'dav2_finetuned'
    first = next(p for p in pairs if p['width'] == 640 and p['model_a'] == 'dav2_pretrained' and p['model_b'] == 'dav2_finetuned')
    assert first['absrel_b_better_count'] == 560
    assert first['absrel_b_better_pct'] == pytest.approx(100 * 560 / 654)
    assert first['absrel_mean_b_minus_a'] == pytest.approx(-row['absrel_finetune_improvement'])


def test_rejects_mismatched_mask_and_wrong_aggregate(data):
    summary, images, run = data
    modified = deepcopy(images)
    modified[0]['mask_sha256'] = 'incorrect'
    with pytest.raises(ValueError, match='mask mismatch'):
        analyze(summary, modified, run)
    modified_summary = deepcopy(summary)
    modified_summary[0]['mae'] = '0.1'
    with pytest.raises(ValueError, match='Summary mismatch'):
        analyze(modified_summary, images, run)


def test_rejects_duplicates_and_nonfinite(data):
    summary, images, run = data
    duplicated = images[:-1] + [images[0]]
    with pytest.raises(ValueError, match='duplicated'):
        analyze(summary, duplicated, run)
    invalid = deepcopy(images)
    invalid[0]['absrel'] = 'nan'
    with pytest.raises(ValueError, match='Non-finite'):
        analyze(summary, invalid, run)
