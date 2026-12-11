import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pytest
from scripts.generate_figures import ROOT, SHOWN_SIZES, load_inputs
from src.plots import (ARTICLE_MODELS, ARTICLE_SIZES, article_error_figure,
                       article_improvement_figure, article_metrics_figure,
                       article_paired_figure, article_qualitative_figure)


@pytest.fixture(scope='module')
def figure_data():
    return load_inputs(ROOT)


def test_curves_match_saved_values(figure_data):
    summary, comparison, pairs, *_ = figure_data
    fig = article_metrics_figure(summary)
    try:
        for axis, metric in zip(fig.axes, ('mae', 'rmse', 'absrel', 'delta1')):
            for line, model in zip(axis.lines, ARTICLE_MODELS):
                np.testing.assert_allclose(line.get_ydata(), [summary[(model, *size)][metric] for size in ARTICLE_SIZES])
    finally:
        plt.close(fig)
    for factory, expected in (
        (lambda: article_improvement_figure(comparison), [comparison[('dav2_finetuned', *s)]['absrel_finetune_improvement_pct'] for s in ARTICLE_SIZES]),
        (lambda: article_paired_figure(pairs), [pairs[s]['absrel_b_better_pct'] for s in ARTICLE_SIZES]),
    ):
        fig = factory()
        try:
            np.testing.assert_allclose(fig.axes[0].lines[0].get_ydata(), expected)
        finally:
            plt.close(fig)


def test_examples_use_selected_data_and_shared_scales(figure_data):
    _, _, _, examples, selection, error_max, _ = figure_data
    ids = list(selection)
    fig = article_qualitative_figure(examples, ids, SHOWN_SIZES)
    try:
        for column, model in enumerate(ARTICLE_MODELS, start=2):
            image = fig.axes[column].images[0]
            np.testing.assert_array_equal(image.get_array(), examples[(model, 640, 480, ids[0])]['prediction'])
            assert image.get_clim() == (0, 10)
    finally:
        plt.close(fig)
    fig = article_error_figure(examples, ids, SHOWN_SIZES, error_max)
    try:
        for column, model in enumerate(ARTICLE_MODELS):
            item = examples[(model, 640, 480, ids[0])]
            image = fig.axes[column].images[0]
            np.testing.assert_array_equal(image.get_array(), abs(item['prediction'] - item['gt']))
            assert image.get_clim() == (0, error_max)
    finally:
        plt.close(fig)
