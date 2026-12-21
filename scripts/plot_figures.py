"""Version3 figures, redrawn from the run summaries (no page crops)."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATA = Path(sys.argv[1]); OUT = Path(sys.argv[2])
plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 9,
                     'axes.titlesize': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
                     'legend.fontsize': 8.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'ps.fonttype': 42})
C = {'source': '#7a7a7a', 'target': '#D55E00', 'healthy': '#0072B2', 'robust': '#009E73', 'pooled': '#CC79A7', 'lh': '#000000'}
MK = {'source': 'v', 'target': 'o', 'healthy': 's', 'robust': '^', 'pooled': 'D', 'lh': 'D'}
LH = Path(sys.argv[3]) if len(sys.argv) > 3 else None
W = 4.6  # svmult text width is 117 mm


def read(p):
    return json.loads((DATA/p).read_text())


def fig_ims_scalers():
    s = read('runs/ims_bias_capacity_v1/summary.json')
    sets = [('conv_bias', 'Conv\nbias\n(48)'), ('conv_dense_bias', '+ Dense\nbias\n(66)'),
            ('conv_bias_gain', '+ channel\ngain\n(96)'), ('affine_conv_bias', '+ input\naffine\n(68)')]
    names = {'source': 'frozen source scaler', 'target': 'target StandardScaler (local)',
             'healthy_meanstd': 'healthy reference mean/std ($H$)', 'robust': 'healthy reference median/MAD ($H$)'}
    lh = {}
    if LH:
        rows = sum((json.loads(f.read_text()) for f in sorted(LH.glob('rows_*.json'))), [])
        for b in (10, 150):
            v = [100*r['test']['accuracy'] for r in rows if r['budget'] == b and r['lr'] == .1 and r['scaler'] == 'labeled_healthy_meanstd']
            assert len(v) == 10
            lh[b] = (np.mean(v), np.std(v, ddof=1))
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.7), sharey=True)
    offs = {'source': -.3, 'target': -.15, 'healthy_meanstd': 0, 'robust': .15}
    for ax, budget in zip(axes, (10, 150)):
        x = np.arange(len(sets))
        for sc, off in offs.items():
            key = sc.split('_')[0]
            m = [next(r for r in s if (r['budget'], r['scaler'], r['params'], r['lr']) == (budget, sc, p, .1)) for p, _ in sets]
            mu = [r['test_accuracy_mean'] for r in m]; sd = [r['test_accuracy_sd'] for r in m]
            ax.errorbar(x+off, mu, yerr=sd, fmt=MK[key], ms=3.6, color=C[key], mfc=C[key] if key != 'source' else 'white',
                        capsize=1.8, elinewidth=.8, lw=0, label=names[sc])
            if sc == 'target':
                for xi, mi, si in zip(x+off, mu, sd):
                    ax.text(xi, 46.2, f'{mi:.1f}', ha='center', va='bottom', fontsize=7.5, color=C['target'])
        if lh:
            ax.errorbar([.3], [lh[budget][0]], yerr=[lh[budget][1]], fmt=MK['lh'], ms=3.6, color=C['lh'], mfc='white',
                        capsize=1.8, elinewidth=.8, lw=0, label='labeled healthy rows $L_h$ only (no $H$)')
        stump = next(r for r in s if (r['budget'], r['params']) == (budget, 'decision_stump'))['test_accuracy_mean']
        ax.axhline(stump, color='k', ls=':', lw=.9, label='one-feature decision stump')
        for k in range(1, len(sets)):
            ax.axvline(k-.5, color='0.85', lw=.5)
        ax.set_xticks(x); ax.set_xticklabels([n for _, n in sets], fontsize=8, linespacing=1.0)
        ax.set_xlim(-.5, len(sets)-.5)
        ax.set_ylim(45, 103); ax.set_title(f'{budget} labeled rows per class'); ax.grid(axis='y', alpha=.3, lw=.5)
    axes[0].set_ylabel('IMS test accuracy (%)')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=2, frameon=False, loc='lower center', bbox_to_anchor=(.5, 0), columnspacing=1.2, handlelength=1.6)
    fig.tight_layout(rect=(0, .235, 1, 1), w_pad=.8)
    fig.savefig(OUT/'ims_scalers.pdf', bbox_inches='tight', pad_inches=0.04); plt.close(fig)


def fig_memory():
    s = read('reports/edge_memory_pi_physical_v1/results.json')['summary']
    order = [('keras_fit_conv_wb', 'Keras fit, Conv W+B (1680)'), ('keras_fit_dense_wb', 'Keras fit, Dense W+B (818)'),
             ('tape_eager_conv_wb', 'eager tape, Conv W+B'), ('tape_eager_conv_bias', 'eager tape, Conv bias (48)'),
             ('tf_function_conv_wb', 'tf.function, Conv W+B'), ('tf_function_conv_bias', 'tf.function, Conv bias'),
             ('numpy_conv_wb', 'NumPy, Conv W+B'), ('numpy_conv_bias', 'NumPy, Conv bias'),
             ('numpy_conv_wb_micro16', 'NumPy, Conv W+B, micro 16'), ('numpy_conv_bias_micro16', 'NumPy, Conv bias, micro 16')]
    rows = [(l, next((r for r in s if r['mode'] == m), None)) for m, l in order]
    rows = [(l, r) for l, r in rows if r is not None]
    fig, ax = plt.subplots(figsize=(W, 2.15))
    y = np.arange(len(rows)); v = [r['memit_incr_mib'][0] for _, r in rows]
    ax.barh(y, v, xerr=[r['memit_incr_mib'][1] or 0 for _, r in rows], height=.7,
            color=['#d9661f' if 'bias' in l.lower() else '#1f77b4' for l, _ in rows], capsize=1.5, error_kw={'lw': .7}, linewidth=0)
    ax.set_yticks(y); ax.set_yticklabels([l for l, _ in rows]); ax.invert_yaxis()
    ax.set_xscale('symlog', linthresh=1); ax.set_xlim(0, 80)
    ax.set_xlabel('memory_profiler increment (MiB, symlog axis)')
    ax.grid(axis='x', alpha=.3, lw=.5)
    for i, val in enumerate(v):
        ax.text(max(val, .02)*1.18, i, f'{val:.2f}', va='center', fontsize=6.5)
    fig.tight_layout(); fig.savefig(OUT/'memory.pdf', bbox_inches='tight', pad_inches=0.04); plt.close(fig)


def fig_lr_sweep():
    s = read('runs/simple_controls_v1/summary.json') + read('runs/reference_robustness_v2/summary.json')

    def get(method, setting, lr):
        if lr == .1:
            r = next(r for r in s if r.get('scenario') == setting and r.get('mode') == 'calibration_only' and r.get('method') == method and r.get('dataset') == 'ball014')
        else:
            r = next(r for r in s if r.get('method') == 'cnn_'+method and r.get('setting') == setting and r.get('lr') == lr and r.get('panel') == 'ball014')
        return r['accuracy_mean'], r['accuracy_sd']
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.2), sharey=True)
    lows = []
    for ax, (setting, title) in zip(axes, (('h24_clean', '0 of 24 fault rows'), ('h24_fault2', '2 of 24'), ('h24_fault6', '6 of 24'))):
        for k, (method, label) in enumerate((('healthy', 'healthy reference mean/std'), ('pooled', 'pooled mean/std ($L \\cup H$)'), ('robust', 'healthy reference median/MAD'))):
            vals = [get(method, setting, lr) for lr in (.001, .01, .1)]
            lows += [m-d for m, d in vals]
            ax.errorbar(np.arange(3)+(k-1)*.14, [m for m, _ in vals], yerr=[d for _, d in vals], marker=MK[method], ms=3.6,
                        capsize=1.8, lw=1, elinewidth=.8, color=C[method], label=label)
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels(['0.001', '0.01', '0.1']); ax.set_xlim(-.4, 2.4)
        ax.set_title(title); ax.grid(axis='y', alpha=.3, lw=.5)
    axes[0].set_ylim(np.floor(min(lows)) - 2, 101.5)
    axes[0].set_ylabel('B014 accuracy (%)')
    axes[1].set_xlabel('Learning rate')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=2, frameon=False, loc='upper center', bbox_to_anchor=(.5, 1.0), columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, .79), w_pad=1.2)
    fig.savefig(OUT/'lr_sweep.pdf', bbox_inches='tight', pad_inches=0.04); plt.close(fig)
    print('lr_sweep ylim low', np.floor(min(lows)) - 2)


fig_ims_scalers(); fig_lr_sweep()
