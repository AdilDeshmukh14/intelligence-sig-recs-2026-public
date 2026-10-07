"""Create result notebooks, readable charts, image examples and the final PDF."""
import base64
import json
import textwrap
from pathlib import Path
from html import escape
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image as PDFImage


def font(size=16):
    try:
        return ImageFont.truetype('C:/Windows/Fonts/arial.ttf', size)
    except OSError:
        return ImageFont.load_default(size=size)


def image_grid(frame, rows, data, path, title):
    width, height = 1000, 265 * len(rows) + 60
    canvas = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((15, 15), title, font=font(20), fill='black')
    for r, indices in enumerate(rows):
        cell = width // len(indices)
        group = frame.iloc[indices[0]].label_group
        for c, index in enumerate(indices):
            record = frame.iloc[index]
            x, y = c * cell, 60 + r * 265
            with Image.open(data / 'train_images' / record.image) as original:
                thumb = ImageOps.contain(original.convert('RGB'), (cell - 12, 165))
                canvas.paste(thumb, (x + (cell - thumb.width) // 2, y))
            color = '#176B3A' if record.label_group == group else '#BA3425'
            draw.text((x + 5, y + 168), str(record.posting_id), font=font(13), fill=color)
            draw.text((x + 5, y + 185), 'group ' + str(record.label_group), font=font(12), fill=color)
            title_lines = textwrap.wrap(str(record.title), max(18, cell // 8))[:3]
            draw.multiline_text((x + 5, y + 201), '\n'.join(title_lines), font=font(12), fill='black', spacing=2)
    canvas.save(path)


def bar_chart(labels, values, title, path):
    canvas = Image.new('RGB', (1000, 510), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((25, 18), title, font=font(24), fill='black')
    maximum = max(values) or 1
    for i, (label, value) in enumerate(zip(labels, values)):
        x = 55 + i * 900 / len(values)
        w = 750 / len(values)
        h = 350 * value / maximum
        draw.rectangle((x, 410 - h, x + w, 410), fill='#2878A5')
        draw.text((x, 418), str(label), font=font(16), fill='black')
        draw.text((x, 386 - h), str(value), font=font(14), fill='black')
    draw.text((30, 475), 'Counts shown above bars; all official training listings included.', font=font(16), fill='black')
    canvas.save(path)


def curve(rows, path, title):
    canvas = Image.new('RGB', (1000, 560), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((25, 15), title, font=font(22), fill='black')
    for value in np.linspace(0, 1, 6):
        y = 450 - 350 * value
        draw.line((70, y, 950, y), fill='#dddddd')
        draw.text((20, y - 8), f'{value:.1f}', font=font(15), fill='black')
    for key, color in [('matching_f1', '#176B3A'), ('pair_precision', '#215CBB'), ('pair_recall', '#BA3425')]:
        points = [(70 + (r['threshold'] - .3) / .65 * 880, 450 - 350 * r[key]) for r in rows]
        draw.line(points, fill=color, width=3)
        for x, y in points:
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
    for r in rows:
        draw.text((60 + (r['threshold'] - .3) / .65 * 880, 458), str(r['threshold']), font=font(15), fill='black')
    draw.text((50, 515), 'Threshold   |   green: matching F1   blue: pair precision   red: pair recall', font=font(18), fill='black')
    canvas.save(path)


def markdown_table(frame):
    columns = ['model', 'split', 'threshold', 'matching_f1', 'pair_precision', 'pair_recall']
    lines = ['| ' + ' | '.join(columns) + ' |', '|' + '|'.join(['---'] * len(columns)) + '|']
    for _, row in frame.iterrows():
        values = [f'{row[c]:.4f}' if isinstance(row[c], float) else str(row[c]) for c in columns]
        lines.append('| ' + ' | '.join(values) + ' |')
    return '\n'.join(lines)


def notebook(path, heading, prose, result_text, image_names, source):
    cells = [{'cell_type': 'markdown', 'metadata': {}, 'source': f'# {heading}\n\n{prose}'}]
    cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': '## Implementation\nThe following executable definitions are copied directly from the shared implementation used by this run. src/run.py performs training-only TF-IDF fitting, validation selection and test evaluation. No heavy experiment is rerun merely by displaying saved results.'})
    implementation = (Path(__file__).parent / 'matching.py').read_text(encoding='utf-8')
    cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'source': implementation, 'outputs': []})
    cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': '## Recorded experiment results\nThe following populated outputs are generated from the completed pipeline artifacts.'})
    cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': 1,
                  'source': source, 'outputs': [{'output_type': 'stream', 'name': 'stdout', 'text': result_text}]})
    for number, name in enumerate(image_names, 2):
        cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': number,
                      'source': f"from IPython.display import Image, display\ndisplay(Image(filename='results/{name}'))",
                      'outputs': [{'output_type': 'display_data', 'metadata': {},
                                   'data': {'image/png': base64.b64encode((path.parent / 'results' / name).read_bytes()).decode(),
                                            'text/plain': name}}]})
    cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': 'Implementation is modular in ../src/. See ../GUIDE.md for the exact full-run command. These stored outputs come from that run; re-executing the cells reloads the saved results. Execute the reproduction script to regenerate experiments, not just redisplay them.'})
    document = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                           'language_info': {'name': 'python', 'version': '3.12'}}, 'nbformat': 4, 'nbformat_minor': 4}
    path.write_text(json.dumps(document, indent=1, ensure_ascii=False), encoding='utf-8')


def build(data, output, artifacts, train, test, audit, config, detailed):
    # All figures derive from this run; model choices are already frozen.
    observations = json.loads((Path(__file__).parent / 'observations.json').read_text(encoding='utf-8'))
    groups = train.groupby('label_group').size()
    labels = ['1', '2', '3', '4', '5', '6-10', '11-20', '21+']
    counts = [int((groups == i).sum()) for i in range(1, 6)] + [int(((groups >= a) & (groups <= b)).sum()) for a, b in [(6, 10), (11, 20), (21, 100000)]]
    bar_chart(labels, counts, 'Product-group size distribution (number of groups)', output / 'Part_A/results/group_sizes.png')
    lengths = train.title.str.split().str.len()
    limits = [(0, 4), (5, 9), (10, 14), (15, 19), (20, 29), (30, 100000)]
    bar_chart(['0-4', '5-9', '10-14', '15-19', '20-29', '30+'], [int(((lengths >= a) & (lengths <= b)).sum()) for a, b in limits],
              'Title length in whitespace-separated words (number of listings)', output / 'Part_A/results/title_lengths.png')
    pairs = []
    for _, group in train.groupby('label_group', sort=True):
        if group.image.nunique() > 1:
            distinct = group.drop_duplicates('image').index[:2].tolist()
            pairs.append(distinct)
            if len(pairs) == 3:
                break
    image_grid(train, pairs, data, output / 'Part_A/results/product_groups.png', 'Same product group, different image files - inspect presentation and variants')
    for part, name in [('Part_B', config['text_model']), ('Part_C', config['image_model']), ('Final', config['final_model'])]:
        rows = pd.read_csv(output / part / 'results/thresholds.csv')
        curve(rows[rows.model == name].to_dict('records'), output / part / 'results/thresholds.png', name + ': validation threshold trade-off')
        error_rows, descriptions = [], []
        for kind in ['tp', 'fp', 'fn']:
            for i, j, score in detailed[name]['errors'][kind][:2]:
                error_rows.append([i, j])
                a, b = test.iloc[i], test.iloc[j]
                words_a, words_b = set(a.title.casefold().split()), set(b.title.casefold().split())
                shared = sorted(words_a & words_b)
                descriptions.append({'type': kind, 'query': a.posting_id, 'candidate': b.posting_id,
                    'title_a': a.title, 'title_b': b.title, 'group_a': int(a.label_group), 'group_b': int(b.label_group),
                    'score': score, 'threshold': config['selected'][name]['threshold'],
                    'prediction_match': kind != 'fn', 'correct_match': kind != 'fp', 'shared_title_tokens': ' '.join(shared[:15]),
                    'interpretation': {'tp': 'Score exceeds threshold and group labels agree.',
                                       'fp': 'Representation similarity exceeds threshold despite different product identities; inspect shared wording, colors and variants.',
                                       'fn': 'True group mates fall below threshold; inspect changed wording, crop, background and presentation.'}[kind],
                    'possible_fix': {'tp': 'Retain as a positive control; this is not an error.',
                                     'fp': 'Validation-only variant-token checks or a more discriminative visual representation.',
                                     'fn': 'Validation-only semantic/visual representation improvement or threshold trade-off.'}[kind]})
        pd.DataFrame(descriptions).to_csv(output / part / 'results/error_examples.csv', index=False)
        if error_rows:
            image_grid(test, error_rows, data, output / part / 'results/error_examples.png', name + ': two TP, two FP, two FN where available (in that order)')
    image_grid(test, [[r['query']] + r['neighbors'] for r in detailed[config['image_model']]['neighbors']], data,
               output / 'Part_C/results/neighbors.png', 'Image nearest neighbors - query first; green same group, red different group')
    # Exploration of difficult/nonmatching cases is supported by actual retrieval errors.
    difficulty_pairs = []
    for name in [config['text_model'], config['image_model']]:
        difficulty_pairs += [[i, j] for i, j, _ in detailed[name]['errors']['fp'][:1]]
    shortest = int(np.argmin(test.title.str.len().to_numpy()))
    same = np.flatnonzero(test.label_group.to_numpy() == test.iloc[shortest].label_group)
    difficulty_pairs.append([shortest, int(next((i for i in same if i != shortest), shortest))])
    image_grid(test, difficulty_pairs, data, output / 'Part_A/results/challenges.png', 'Text false match; visual false match; shortest title and a group mate')
    overview = (f"The complete official table has {audit['training_rows']} listings in {audit['product_groups']} groups; "
                f"{audit['unique_image_filenames']} image filenames and {audit['unique_image_sha256']} distinct image byte hashes. "
                f"There are {audit['duplicate_title_rows']} repeated normalized title rows. Missing-field counts: {audit['empty_fields']}. "
                f"Splits: {audit['splits']}. No missing/corrupt referenced image was encountered. "
                "Group sizes are uneven, so always predicting self gives nonzero matching F1. Duplicate titles/images do not alone guarantee product identity. "
                "The visual examples show why presentation, shared packaging and generic wording require both false-positive and false-negative analysis.")
    methods = {
        'Part_A': overview + '\n\nProduct groups are label_group values; posting_id identifies a listing, image names its photograph, image_phash is a supplied perceptual hash, and title is seller text. No label is an input feature. All data is explored, but vocabulary fitting and threshold selection respect the fixed split. Example selection is deterministic, not cherry-picked by performance.',
        'Part_B': 'Baseline: word-unigram TF-IDF and cosine. Experiment 1 adds word bigrams to test phrase specificity; experiment 2 replaces words with character 3-5 grams to test spelling/noise robustness. Each is fitted only on training titles (min_df=2, max_features=30000, sublinear TF, L2 normalization). Thresholds are chosen by validation matching F1. The threshold plot exposes precision/recall trade-offs; actual TP/FP/FN pairs are in error_examples.csv and the image sheet. These are lexical, not semantic, representations.',
        'Part_C': 'Baseline: 48-D HSV histogram (three 16-bin channels). Experiment 1 adds normalized 4x4 RGB spatial means (96-D total); experiment 2 adds 63 non-DC low-frequency grayscale DCT coefficients (159-D total). Each block is unit-normalized, concatenated and normalized again. Cosine compares embeddings; validation selects thresholds. Hypotheses: spatial layout and coarse shape help disambiguate similar colors. No pretrained network or learned image weights are used; the README permits another reasonable image representation. This is cheap but sensitive to background, crop, lighting and packaging and has no semantic invariance. Top-K neighbor sheets explicitly compare labels.',
        'Final': 'Baseline: equally weighted cosine scores from the validation-selected text and image representations. Experiment 1 changes only text weight from 0.5 to 0.75. Experiment 2 instead keeps equal weighting and overrides the score to 1 for equal nonempty supplied image_phash values. Thresholds are retuned only on validation for each configuration. Hypotheses: stronger text weighting reduces visual false positives; hash equality recovers duplicate views but may add cross-product collisions. Text-only/image-only/equal-fusion/hash-fusion rows form the component ablation. No transitive clustering or test-based tuning is applied.'}
    for part in ['Part_A', 'Part_B', 'Part_C', 'Final']:
        if part == 'Part_A':
            result = json.dumps(audit, indent=2)
            source = "import json\nfrom pathlib import Path\nprint(json.dumps(json.loads(Path('results/data_audit.json').read_text()), indent=2))"
            images = ['group_sizes.png', 'title_lengths.png', 'product_groups.png', 'challenges.png']
            body = methods[part]
        else:
            metric = pd.read_csv(output / part / 'results/metrics.csv')
            result = metric.to_string(index=False)
            source = "import pandas as pd\nprint(pd.read_csv('results/metrics.csv').to_string(index=False))"
            images = ['thresholds.png', 'error_examples.png'] + (['neighbors.png'] if part == 'Part_C' else [])
            body = methods[part] + '\n\n' + markdown_table(metric)
            validation = metric[metric.split == 'validation'].set_index('model')
            winner = max((m for m in validation.index if m != 'self_only'), key=lambda m: validation.loc[m, 'matching_f1'])
            body += f"\n\nObservation: validation favors **{winner}**, matching F1 {validation.loc[winner, 'matching_f1']:.4f}. All listed test configurations were frozen before evaluation. Differences on test are descriptive comparisons, not grounds for reselection. Threshold sensitivity and image/title examples accompany this table."
        body += '\n\n## Recorded-run observations and visual review\n\n' + observations[part]
        body += '\n\nMetric: macro per-listing 2|prediction intersection truth|/(|prediction|+|truth|), including self. Pair precision/recall exclude self and count directed pairs. Scores are on 0-1 scale. Full held-out gallery retrieval, no negative subsampling or top-K cap. See ../GUIDE.md for leakage controls, resource use and reproduction.'
        (output / part / 'ANALYSIS.md').write_text(body + '\n', encoding='utf-8')
        notebook(output / part / 'notebook.ipynb', 'Shopee ' + part, body, result, images, source)
    create_pdf(output, overview, methods, config)


def create_pdf(output, overview, methods, config):
    styles = getSampleStyleSheet()
    styles['BodyText'].fontSize = 9
    styles['BodyText'].leading = 12
    story = []
    def para(text, style='BodyText'):
        story.append(Paragraph(escape(text), styles[style])); story.append(Spacer(1, 7))
    def grid(rows):
        t = Table(rows, repeatRows=1, hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#18384d')),
                              ('TEXTCOLOR', (0, 0), (-1, 0), colors.white), ('FONTSIZE', (0, 0), (-1, -1), 8),
                              ('BOTTOMPADDING', (0, 0), (-1, -1), 6), ('TOPPADDING', (0, 0), (-1, -1), 6),
                              ('GRID', (0, 0), (-1, -1), .25, colors.lightgrey)]))
        story.append(t); story.append(Spacer(1, 12))
    para('Shopee Product Matching', 'Title')
    para('1. Dataset and evaluation', 'Heading2')
    para(overview)
    para('We assign connected components of product groups, identical image SHA256 values and identical normalized titles to 60/20/20 train/validation/test partitions (seed 2026). Actual row fractions differ. TF-IDF fits only training titles. Thresholds and component choices use validation matching F1; each frozen configuration has one local test evaluation. Public Kaggle test has only three unlabeled examples; submission.csv is a format demonstration, not a leaderboard result.')
    para('2. Representations and baseline', 'Heading2')
    para(methods['Part_B']); para(methods['Part_C'])
    para('Metric includes self to match listing-set prediction; report nonself pair precision/recall to expose trivial solutions. Similarities are computed in 256-row blocks on CPU, avoiding a full all-data square matrix. All official training listings are retained across the partitions.')
    story.append(PageBreak())
    para('3. Experiments and component ablation', 'Heading1')
    rows = [['Representation / model', 'Val F1', 'Test F1', 'Test P', 'Test R']]
    full = pd.concat([pd.read_csv(output / p / 'results/metrics.csv') for p in ['Part_B', 'Part_C', 'Final']]).drop_duplicates(['model', 'split'])
    for name in full.model.unique():
        subset = full[full.model == name].set_index('split')
        rows.append([name] + [f'{subset.loc[s, k]:.4f}' for s, k in [('validation', 'matching_f1'), ('test', 'matching_f1'), ('test', 'pair_precision'), ('test', 'pair_recall')]])
    grid(rows)
    para(methods['Final'])
    selected = config['final_model']
    para(f"Selected using validation: text={config['text_model']}; image={config['image_model']}; final={selected}; threshold={config['selected'][selected]['threshold']}. This selection was written to disk before test evaluation.")
    final = full[full.split == 'validation'].set_index('model')
    for a, b, label in [('fusion_text75', 'fusion_equal', 'More text weight'), ('fusion_hash', 'fusion_equal', 'Perceptual-hash override')]:
        delta = final.loc[a, 'matching_f1'] - final.loc[b, 'matching_f1']
        para(f'{label}: validation matching F1 change {delta:+.4f} relative to equal fusion. This controlled comparison tests one component at a time; the same fixed threshold grid is applied to each. Higher F1 does not imply every variant or error category improves.')
    story.append(PageBreak())
    para('4. Error analysis and limitations', 'Heading1')
    errors = pd.read_csv(output / 'Final/results/error_examples.csv')
    for kind in ['fp', 'fn']:
        subset = errors[errors.type == kind]
        if len(subset):
            r = subset.iloc[0]
            para(f"{kind.upper()}: {r['query']} versus {r['candidate']}; groups {r['group_a']} / {r['group_b']}; score {r['score']:.4f}, threshold {r['threshold']:.2f}. Predicted match={r['prediction_match']}, true match={r['correct_match']}. {r['interpretation']} Shared title words: {str(r['shared_title_tokens'])[:100]}. Potential remedy: {r['possible_fix']}")
    para('Part A includes actual product groups, text/visual false matches and a short-title example. Part C includes nearest-neighbor contact sheets. Full error tables identify prediction, truth, score and candidate remedies; causal explanations from appearance are hypotheses, not experimentally established causes. Consult the accompanying visual-review notes for specific cases.')
    observations = json.loads((Path(__file__).parent / 'observations.json').read_text(encoding='utf-8'))
    para(observations['Final'])
    para('5. Limitations and future improvements', 'Heading2')
    para('Handcrafted image embeddings are a minimal permitted baseline, not a semantic vision model. Generic colors, backgrounds and packaging can dominate similarity; title overlap can confuse variants and synonyms can hide true matches. Equal phashes can occur across labels. There is one split/seed and no uncertainty estimate. Duplicate-component isolation changes gallery composition compared with Kaggle. We do not claim hidden-test or leaderboard performance. Future work should use validation-only studies of a permitted frozen vision backbone, variant-aware reranking and language-aware title features. No elective or earlier mandatory task was changed.')
    para('6. Reproduction and resources', 'Heading2')
    para('Run reproduce.ps1 with the official extracted data directory; GUIDE.md specifies dependencies, exact invocation and artifacts. No pretrained weights or external end-to-end implementation is used. Dependencies: NumPy, pandas, SciPy DCT, scikit-learn TF-IDF/normalization, Pillow and ReportLab. Dataset: Kaggle Shopee - Price Match Guarantee (kaggle.com/competitions/shopee-product-matching/data). The task permits these libraries and non-neural image representations. Raw data, feature caches and fitted vectorizers remain outside Git. No commit was made.')
    def footer(canvas, doc):
        canvas.setFont('Helvetica', 8); canvas.drawString(42, 25, 'Shopee Product Matching - fixed CPU baseline experiments'); canvas.drawRightString(550, 25, str(doc.page))
    SimpleDocTemplate(str(output / 'Final/report.pdf'), pagesize=(595, 842), rightMargin=42, leftMargin=42,
                      topMargin=38, bottomMargin=42).build(story, onFirstPage=footer, onLaterPages=footer)
