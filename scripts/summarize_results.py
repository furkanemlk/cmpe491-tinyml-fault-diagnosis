"""Export observed results, uncertainty across seeds, and a standalone figure."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LABELS = {'none': 'No adaptation', 'dense_wb': 'Dense W+B', 'conv_wb': 'Conv W+B',
          'dense_bias': 'Dense bias', 'conv_bias': 'Conv bias',
          'random': 'Random 4 filters', 'selected': 'Ranked 4 filters'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    config = json.loads((args.run / 'config.json').read_text())
    expected = [args.run / f'seed_{seed}' / f'{method}_n{n}.json'
                for seed in config['seeds'] for n in config['samples'] for method in LABELS]
    missing = [str(p) for p in expected if not p.exists()]
    if missing:
        raise ValueError(f'Experiment incomplete; missing {len(missing)} results: {missing[:3]}')
    rows = []
    for p in sorted(args.run.glob('seed_*/*.json')):
        if p.name == 'splits.json': continue
        d = json.loads(p.read_text())
        row = {k: d[k] for k in ['strategy', 'seed', 'samples_per_class', 'epochs',
                                 'trainable_parameters', 'selection_seconds', 'training_seconds',
                                 'total_adaptation_seconds', 'process_rss_before_mib',
                                 'process_rss_peak_mib', 'process_rss_delta_mib', 'adam_state_bytes',
                                 'trainable_parameter_bytes', 'cpu_inference_ms_batch1']}
        row.update(d['test'])
        row.pop('confusion_matrix')
        row['test_count'] = len(d['test_labels'])
        row['result_file'] = str(p.resolve())
        rows.append(row)
    if not rows: raise ValueError('No results found')
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'observed_results.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summaries = []
    for n in sorted({r['samples_per_class'] for r in rows}):
        for method in LABELS:
            group = [r for r in rows if r['samples_per_class'] == n and r['strategy'] == method]
            if not group: continue
            d = {'samples_per_class': n, 'strategy': method, 'runs': len(group),
                 'trainable_parameters': group[0]['trainable_parameters'],
                 'epochs': sorted({r['epochs'] for r in group}),
                 'test_counts': sorted({r['test_count'] for r in group})}
            for metric in ['accuracy', 'f1_fault', 'recall_fault', 'recall_healthy',
                           'total_adaptation_seconds', 'process_rss_peak_mib', 'process_rss_delta_mib',
                           'adam_state_bytes']:
                values = [r[metric] for r in group]
                d[metric + '_mean'] = float(np.mean(values))
                d[metric + '_std'] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.
            summaries.append(d)
    (args.out / 'summary.json').write_text(json.dumps({'config': config, 'summary': summaries}, indent=2))
    budgets = sorted({r['samples_per_class'] for r in rows})
    fig, axes = plt.subplots(len(budgets), 2, figsize=(13, 4.5 * len(budgets)), squeeze=False)
    for i, n in enumerate(budgets):
        group = [d for d in summaries if d['samples_per_class'] == n]
        x = np.arange(len(group))
        labels = [LABELS[d['strategy']] for d in group]
        colors = ['#117C83' if d['strategy'] == 'selected' else '#8795A4' for d in group]
        for ax, metric, ylabel, factor in [(axes[i, 0], 'f1_fault', 'Fault-class F1 (%)', 100),
                                          (axes[i, 1], 'total_adaptation_seconds', 'Total adaptation time (s)', 1)]:
            ax.bar(x, [d[metric+'_mean'] * factor for d in group],
                   yerr=[d[metric+'_std'] * factor for d in group], color=colors, capsize=3)
            ax.set_xticks(x, labels, rotation=28, ha='right')
            ax.set_ylabel(ylabel)
            ax.set_xlabel('Update strategy')
            ax.set_title(f'{n} target-training windows per class')
            ax.spines[['top', 'right']].set_visible(False)
            if factor == 100: ax.set_ylim(0, 105)
    title = 'CWRU load-transfer pilot' if config['data_metadata']['target'] == 'cwru-load' else 'CWRU to IMS pseudo-label experiment'
    schedule = ('Bias-only: 300 epochs; other updates: 100 epochs' if config['paper_bias_epochs'] else
                f"All updates: {config['epochs']} epochs")
    fig.suptitle(title + ' — observed local CPU results\n' + schedule, fontsize=15)
    fig.text(.5, .01, f"Source: {args.run.name}; mean ± sample SD across seeds {config['seeds']}. "
             'Same splits within each seed. Timing includes ranking. Not Raspberry Pi or ESP32.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .055, 1, .92))
    fig.savefig(args.out / 'comparison.png', dpi=180)
    plt.close(fig)
    lines = ['# İlk kodlama sonuçları', '', f'Deney: {title}.',
             'Bu dosyadaki sayılar gerçek çalıştırmalardan üretilmiştir. Makaledeki tablo değerleri değildir.', '',
             '## Kapsam ve sınırlamalar', '',
             '- Kod, 10 özellik ve 2.498 parametreli CNN mimarisini yeniden uygular.',
             '- Seçim adayı: hedef eğitim etiketlerinden hesaplanan gradyan büyüklüğüyle ikinci evrişim katmanından 4 filtre seçimi; tüm evrişim bias değerleri de güncellenir.',
             '- Bu bir ilk deney adayıdır. Özgünlük, gerçek RAM bütçesi altında çalışabilme veya donanım başarısı iddiası yoktur.',
             '- Test etiketleri seçim/eğitim için kullanılmaz. Ölçekleyici yalnızca kaynak eğitim verisinde öğrenilir.',
             f"- Her koşunun test örnek sayısı: {sorted({r['test_count'] for r in rows})}. Seed sayısı: {len(config['seeds'])}.",
             '- Random window split aynı kayıt içindeki benzerlikleri koruyabilir. Yeni makineye genelleme kanıtı sayılmaz.',
             '- Peak RSS bütün Python/PyTorch sürecini kapsar; makalenin profiler değerleriyle doğrudan kıyaslanmaz.',
             ('- Makaledeki eğitim düzeni: bias-only 300, diğer uyarlamalar 100 epoch. Eşit eğitim turu bütçesi değildir.'
              if config['paper_bias_epochs'] else
              f"- {config['epochs']} epoch eşit eğitim turu karşılaştırmasıdır. Makaledeki bias-only 300 epoch düzeninden farklıdır."), '',
             '## Gözlenen karşılaştırmalar', '']
    if config['data_metadata']['target'] == 'ims':
        lines[lines.index('## Gözlenen karşılaştırmalar'):lines.index('## Gözlenen karşılaştırmalar')] = [
            '**IMS etiketleri MAD > 0,06 kuralından üretilmiştir; MAD aynı zamanda bir girdi özelliğidir. '
            'Bu sonuçlar bağımsız fiziksel arıza etiketleriyle doğrulama veya arızayı önceden tahmin etme başarısı değildir.**', '',
            f"Ham CWRU pencere sayıları (sağlam/arıza): {config['data_metadata']['source_counts']}. "
            'Kaynak sınıfları küçük sınıfa göre dengelenmiştir. Makaledeki veri miktarı ve özel LPS deneyi birebir tekrarlanmamıştır.', '']
    for n in budgets:
        lines.append(f'### Hedef eğitim sınıf başına {n} pencere')
        lines.append('')
        for d in summaries:
            if d['samples_per_class'] != n: continue
            lines.append(f"- {LABELS[d['strategy']]}: doğruluk %{100*d['accuracy_mean']:.2f}, "
                         f"arıza F1 %{100*d['f1_fault_mean']:.2f} ± {100*d['f1_fault_std']:.2f}, "
                         f"arıza recall %{100*d['recall_fault_mean']:.2f}, toplam uyarlama {d['total_adaptation_seconds_mean']:.3f} s, "
                         f"güncellenen parametre {d['trainable_parameters']}, epoch {d['epochs']}.")
        lines.append('')
    lines += ['## Sonuçların dosyaları', '', '- observed_results.csv: her koşul ve seed için ham ölçümler.',
              '- summary.json: ortalama, standart sapma ve deney yapılandırması.',
              '- comparison.png: F1 ve süre karşılaştırması.',
              '- runs klasörü: veri kimlikleri, model ağırlıkları, kayıp değerleri ve test tahminleri.']
    (args.out / 'SONUCLAR.md').write_text('\n'.join(lines))
    print(json.dumps(summaries, indent=2))


if __name__ == '__main__': main()
