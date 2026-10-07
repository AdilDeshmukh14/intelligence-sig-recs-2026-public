"""Vanilla neural CTR from ordinary PyTorch layers; no pretrained components."""
import argparse
import copy
import csv
import hashlib
import html
import json
import os
from pathlib import Path
import platform
import random
import sys
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (accuracy_score, average_precision_score, auc,
                             f1_score, log_loss, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
import torch
from torch import nn

NUMERIC = [f"integer_feature_{i}" for i in range(1, 14)]
CATEGORICAL = [f"categorical_feature_{i}" for i in range(1, 27)]
FEATURES = NUMERIC + CATEGORICAL


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_frame(path):
    frame = pd.read_csv(path, dtype={c: "string" for c in CATEGORICAL})
    if list(frame.columns) != ["label"] + FEATURES:
        raise ValueError(f"Unexpected columns/order in {path}.")
    if frame.label.isna().any() or not frame.label.isin([0, 1]).all():
        raise ValueError("Labels must be nonmissing binary values.")
    for column in NUMERIC:
        values = frame[column].dropna().to_numpy(dtype=float)
        if not np.isfinite(values).all() or not (values == np.floor(values)).all():
            raise ValueError(f"{column} contains noninteger or infinite values.")
    return frame


class Preprocessor:
    """All fitted values come from the training split, never validation or test."""
    def fit(self, train):
        values = train[NUMERIC].to_numpy(dtype=float)
        self.median = np.nanmedian(values, axis=0)
        self.median = np.nan_to_num(self.median, nan=0.)
        values = np.where(np.isnan(values), self.median, values)
        values = np.sign(values) * np.log1p(np.abs(values))
        self.mean, self.std = values.mean(0), values.std(0)
        self.std[self.std < 1e-8] = 1.
        # Index 0 = missing; 1 = rare/unseen. Train rare values teach the fallback vector.
        self.vocabularies = []
        for column in CATEGORICAL:
            counts = train[column].dropna().value_counts()
            frequent = sorted(counts[counts >= 2].index.tolist())
            self.vocabularies.append({value: index + 2 for index, value in enumerate(frequent)})
        return self

    def transform(self, frame):
        values = frame[NUMERIC].to_numpy(dtype=float)
        missing = np.isnan(values)
        values = np.where(missing, self.median, values)
        values = np.sign(values) * np.log1p(np.abs(values))
        numeric = np.concatenate([(values - self.mean) / self.std, missing.astype(float)], axis=1)
        categorical = np.column_stack([
            frame[column].map(vocab).fillna(1).where(frame[column].notna(), 0).to_numpy(dtype=np.int64)
            for column, vocab in zip(CATEGORICAL, self.vocabularies)])
        if not np.isfinite(numeric).all():
            raise ValueError("Preprocessing produced nonfinite numerical inputs.")
        return (torch.tensor(numeric, dtype=torch.float32),
                torch.tensor(categorical, dtype=torch.long),
                torch.tensor(frame.label.to_numpy(), dtype=torch.float32))

    def export(self):
        return {"median": self.median.tolist(), "mean": self.mean.tolist(), "std": self.std.tolist(),
                "vocabularies": self.vocabularies, "numeric_columns": NUMERIC,
                "categorical_columns": CATEGORICAL, "minimum_category_frequency": 2}


class NeuralCTR(nn.Module):
    def __init__(self, cardinalities, embedding_dimension, hidden_layers, dropout, prior):
        super().__init__()
        self.embeddings = nn.ModuleList([nn.Embedding(count, embedding_dimension) for count in cardinalities])
        width = 26 + len(cardinalities) * embedding_dimension
        layers = []
        for next_width in hidden_layers:
            layers.extend([nn.Linear(width, next_width), nn.ReLU()])
            if dropout:
                layers.append(nn.Dropout(dropout))
            width = next_width
        self.hidden = nn.Sequential(*layers)
        self.output = nn.Linear(width, 1)
        # Random learned feature representations; initialize output intercept to train prevalence.
        for embedding in self.embeddings:
            nn.init.normal_(embedding.weight, std=0.05)
        nn.init.constant_(self.output.bias, float(np.log(prior / (1 - prior))))

    def forward(self, numeric, categorical):
        embedded = [table(categorical[:, column]) for column, table in enumerate(self.embeddings)]
        combined = torch.cat([numeric, *embedded], dim=1)
        return self.output(self.hidden(combined)).squeeze(1)  # Raw logits, shape [batch].


@torch.no_grad()
def probabilities(model, tensors):
    model.eval()  # Disables dropout for validation and test.
    numeric, categorical, _ = tensors
    return torch.cat([torch.sigmoid(model(numeric[start:start+2048], categorical[start:start+2048]))
                      for start in range(0, len(numeric), 2048)]).numpy()


def score(labels, probability, threshold=0.5):
    if not np.isfinite(probability).all():
        raise ValueError("Nonfinite predictions.")
    predicted = probability >= threshold
    precision, recall, _ = precision_recall_curve(labels, probability)
    return {"n": len(labels), "roc_auc": float(roc_auc_score(labels, probability)),
            "pr_auc_ap": float(average_precision_score(labels, probability)),
            "pr_auc_trapezoid": float(auc(recall, precision)),
            "accuracy": float(accuracy_score(labels, predicted)),
            "log_loss": float(log_loss(labels, probability, labels=[0, 1])),
            "f1": float(f1_score(labels, predicted, zero_division=0)),
            "precision": float(precision_score(labels, predicted, zero_division=0)),
            "recall": float(recall_score(labels, predicted, zero_division=0)),
            "threshold": float(threshold), "brier": float(np.mean((probability-labels)**2))}


def choose_threshold(labels, probability):
    grid = np.arange(1, 100) / 100
    # First (lowest) threshold wins ties; fixed grid selected before viewing test errors.
    return float(grid[np.argmax([f1_score(labels, probability >= t, zero_division=0) for t in grid])])


def fit_model(train, validation, cardinalities, config, seed, max_epochs, patience):
    seed_everything(seed)
    prior = float(train[2].mean())
    model = NeuralCTR(cardinalities, config["embedding_dimension"], config["hidden_layers"], config["dropout"], prior)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    criterion = nn.BCEWithLogitsLoss()
    generator = torch.Generator().manual_seed(seed)
    best_loss, stale, best_epoch = float("inf"), 0, 0
    best_state = None
    history = []
    started = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = torch.randperm(len(train[2]), generator=generator)
        summed_loss = 0.
        for indices in order.split(512):
            numeric, categorical, labels = [tensor[indices] for tensor in train]
            optimizer.zero_grad()  # Do not accumulate gradients across batches.
            logits = model(numeric, categorical)  # Forward pass.
            loss = criterion(logits, labels)  # Numerically stable binary cross entropy.
            loss.backward()  # Autograd computes chain-rule gradients for participating parameters.
            optimizer.step()  # Adam updates embeddings, hidden layers and output weights/biases.
            summed_loss += loss.item() * len(indices)
        train_p = probabilities(model, train)
        val_p = probabilities(model, validation)
        train_loss = float(log_loss(train[2].numpy(), train_p, labels=[0,1]))
        val_loss = float(log_loss(validation[2].numpy(), val_p, labels=[0,1]))
        history.append({"epoch": epoch, "batch_training_bce": summed_loss / len(train[2]),
                        "training_log_loss": train_loss, "validation_log_loss": val_loss,
                        "validation_roc_auc": float(roc_auc_score(validation[2].numpy(), val_p)),
                        "runtime_seconds": time.perf_counter() - started})
        if val_loss < best_loss:
            best_loss, stale, best_epoch = val_loss, 0, epoch
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        print(f"{config['name']} epoch={epoch} train={train_loss:.5f} val={val_loss:.5f}", flush=True)
        if stale >= patience:
            break
    model.load_state_dict(best_state)
    return model, history, best_epoch, time.perf_counter() - started


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2), encoding="utf-8")


def plot(path, title, series, xlabel, ylabel, fixed_unit=False):
    values = [y for _, _, ys in series for y in ys]
    xs_all = [x for _, xs, _ in series for x in xs]
    xmin, xmax = min(xs_all), max(xs_all)
    ymin, ymax = min(values), max(values)
    pad = max((ymax-ymin)*.05, .001)
    ymin, ymax = (0,1) if fixed_unit else (ymin-pad,ymax+pad)
    def position(x,y):
        return 85+600*(x-xmin)/max(xmax-xmin,1e-10), 330-260*(y-ymin)/(ymax-ymin)
    content = ['<svg xmlns="http://www.w3.org/2000/svg" width="850" height="500">',
               '<rect width="850" height="500" fill="white"/>', '<g font-family="Arial" font-size="13">',
               f'<text x="30" y="30" font-size="18">{html.escape(title)}</text>']
    for y in np.linspace(ymin,ymax,5):
        _, yp=position(xmin,y)
        content += [f'<path d="M85 {yp} H685" stroke="#ddd"/>',f'<text x="20" y="{yp+4}">{y:.3f}</text>']
    for x in np.linspace(xmin,xmax,5):
        xp,_=position(x,ymin)
        content.append(f'<text x="{xp-10}" y="350">{x:.2f}</text>')
    content += [f'<text x="220" y="380">{html.escape(xlabel)}</text>',f'<text x="85" y="58">{html.escape(ylabel)}</text>']
    for index,(name,xs,ys) in enumerate(series):
        color=['#1565c0','#c62828','#2e7d32','#7b1fa2'][index%4]
        points=' '.join(f'{position(x,y)[0]:.2f},{position(x,y)[1]:.2f}' for x,y in zip(xs,ys))
        content += [f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>',
                    f'<text x="85" y="{408+index*20}" fill="{color}">{html.escape(name)}</text>']
    Path(path).write_text('\n'.join(content+['</g></svg>']),encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--artifacts-dir',type=Path,required=True,help='External directory for weights, vocabularies, split indices')
    parser.add_argument('--output-dir',type=Path,default=Path(__file__).parent/'results')
    parser.add_argument('--seed',type=int,default=2026)
    parser.add_argument('--max-epochs',type=int,default=25)
    parser.add_argument('--patience',type=int,default=4)
    args=parser.parse_args()
    if min(args.max_epochs,args.patience)<1:
        parser.error('Epoch cap and patience must be positive.')
    repo=Path(__file__).resolve().parents[4]
    if args.artifacts_dir.resolve().is_relative_to(repo):
        parser.error('Model artifacts must stay outside the recruitment repository.')
    for directory in (args.output_dir,args.artifacts_dir):
        if directory.exists() and any(directory.iterdir()):
            parser.error(f'Choose an empty directory; preserving previous run: {directory}')
        directory.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    seed_everything(args.seed)
    source=load_frame(args.data_dir/'train.csv')
    test=load_frame(args.data_dir/'test.csv')
    train_ids,val_ids=train_test_split(np.arange(len(source)),test_size=.2,stratify=source.label,random_state=args.seed)
    train,val=source.iloc[train_ids],source.iloc[val_ids]
    # Integrity inspection uses feature values only, not test outcomes for selection.
    hashes=[pd.util.hash_pandas_object(frame[FEATURES],index=False) for frame in (train,val,test)]
    overlaps=[len(set(hashes[a])&set(hashes[b])) for a,b in ((0,1),(0,2),(1,2))]
    duplicates={name:{'full_rows':int(frame.duplicated().sum()),'feature_rows':int(frame[FEATURES].duplicated().sum())}
                for name,frame in [('source_train',source),('test',test)]}
    if any(overlaps) or any(row['feature_rows'] for row in duplicates.values()):
        raise ValueError('Duplicate/overlapping feature rows require an explicit grouping protocol; aborting.')
    preprocessing=Preprocessor().fit(train)
    train_t,val_t,test_t=[preprocessing.transform(frame) for frame in (train,val,test)]
    cardinalities=[len(v)+2 for v in preprocessing.vocabularies]
    audit={'files':{name:digest(args.data_dir/name) for name in ('train.csv','test.csv')},
           'duplicates':duplicates,'overlap_train_val_train_test_val_test':overlaps,
           'split_seed':args.seed,'split_counts':{'train':len(train),'validation':len(val),'test':len(test)},
           'training_positive_count':int(train.label.sum()),'training_positive_fraction':float(train.label.mean()),
           'validation_positive_count':int(val.label.sum()),
           'numeric_input_width':26,'categorical_fields':26,'cardinalities_including_special_tokens':cardinalities}
    write_json(args.output_dir/'data_audit.json',audit)
    statistics=[]
    for column in FEATURES:
        record={'feature':column,'type':'numeric' if column in NUMERIC else 'categorical',
                'train_missing':int(train[column].isna().sum()),'validation_missing':int(val[column].isna().sum()),
                'test_missing':int(test[column].isna().sum()),'train_distinct_nonmissing':int(train[column].nunique())}
        if column in NUMERIC:
            record.update({key:float(value) for key,value in train[column].describe().items()})
        else:
            vocab=preprocessing.vocabularies[CATEGORICAL.index(column)]
            for name,frame in [('validation',val),('test',test)]:
                record[name+'_rare_or_unseen']=int((frame[column].notna() & ~frame[column].isin(vocab)).sum())
        statistics.append(record)
    write_csv(args.output_dir/'feature_statistics.csv',statistics)
    write_json(args.artifacts_dir/'preprocessing.json',preprocessing.export())
    np.savez(args.artifacts_dir/'split_indices.npz',train=train_ids,validation=val_ids)

    # Non-neural sanity baseline: learned training prevalence, evaluated on validation first.
    prior=float(train.label.mean())
    baseline_val=score(val.label.to_numpy(),np.full(len(val),prior),.5)
    write_json(args.output_dir/'baseline_validation.json',baseline_val)
    configurations=[{'name':'small','embedding_dimension':4,'hidden_layers':[32],'dropout':0.},
                    {'name':'deeper','embedding_dimension':4,'hidden_layers':[64,32],'dropout':0.},
                    {'name':'deeper_dropout','embedding_dimension':4,'hidden_layers':[64,32],'dropout':.2}]
    experiments=[]; models={}; histories={}
    for config in configurations:
        model,history,best_epoch,runtime=fit_model(train_t,val_t,cardinalities,config,args.seed,args.max_epochs,args.patience)
        val_probability=probabilities(model,val_t)
        metrics=score(val.label.to_numpy(),val_probability)
        row={**config,**metrics,'best_epoch':best_epoch,'epochs_run':len(history),
             'parameters':sum(p.numel() for p in model.parameters()),'runtime_seconds':runtime,
             'best_training_log_loss':history[best_epoch-1]['training_log_loss'],
             'last_training_log_loss':history[-1]['training_log_loss'],'last_validation_log_loss':history[-1]['validation_log_loss']}
        experiments.append(row); models[config['name']]=model; histories[config['name']]=history
        write_csv(args.output_dir/(config['name']+'_history.csv'),history)
        plot(args.output_dir/(config['name']+'_learning.svg'),config['name']+': training and validation',
             [('Training',[r['epoch'] for r in history],[r['training_log_loss'] for r in history]),
              ('Validation',[r['epoch'] for r in history],[r['validation_log_loss'] for r in history])], 'Epoch','Log loss')
    winner=min(experiments,key=lambda row:row['log_loss'])
    model=models[winner['name']]
    val_probability=probabilities(model,val_t)
    threshold=choose_threshold(val.label.to_numpy(),val_probability)
    selected={'configuration':winner,'selection_metric':'validation log loss','threshold':threshold,
              'threshold_rule':'maximum validation F1 on 0.01..0.99 grid; lowest threshold breaks ties',
              'learning_rate':.001,'optimizer':'Adam','weight_decay':1e-5,'batch_size':512,
              'seed':args.seed,'max_epochs':args.max_epochs,'patience':args.patience}
    write_json(args.output_dir/'selected_configuration.json',selected)
    torch.save(model.state_dict(),args.artifacts_dir/'selected_weights.pt')
    # Only now produce final test predictions, once. All metrics reuse this same vector.
    test_probability=probabilities(model,test_t)
    results=[]
    for split,frame,p in [('validation',val,val_probability),('test',test,test_probability)]:
        results.append({'split':split,'model':'constant_prevalence',**score(frame.label.to_numpy(),np.full(len(frame),prior),.5)})
        for label,t in [('selected_at_0.5',.5),('selected_at_validation_F1_threshold',threshold)]:
            results.append({'split':split,'model':label,**score(frame.label.to_numpy(),p,t)})
        # Equal-count reliability bins are more informative for this low click rate.
        calibration=[]
        for indices in np.array_split(np.argsort(p),10):
            calibration.append({'split':split,'n':len(indices),'mean_probability':float(p[indices].mean()),
                                'observed_click_rate':float(frame.label.to_numpy()[indices].mean())})
        write_csv(args.output_dir/(split+'_calibration.csv'),calibration)
        upper=max(max(r['mean_probability'],r['observed_click_rate']) for r in calibration)*1.1
        plot(args.output_dir/(split+'_reliability.svg'),split+': equal-count reliability bins',
             [('Model',[r['mean_probability'] for r in calibration],[r['observed_click_rate'] for r in calibration]),
              ('Perfect calibration',[0,upper],[0,upper])],'Mean predicted probability','Observed click fraction')
        precision,recall,_=precision_recall_curve(frame.label,p)
        keep=np.unique(np.linspace(0,len(recall)-1,min(400,len(recall))).astype(int))
        plot(args.output_dir/(split+'_precision_recall.svg'),split+': precision-recall curve',
             [('Selected model',recall[keep].tolist(),precision[keep].tolist()),
              ('Click prevalence',[0,1],[float(frame.label.mean())]*2)],'Recall','Precision',True)
    write_csv(args.output_dir/'comparison.csv',results)
    write_csv(args.output_dir/'validation_experiments.csv',experiments)
    plot(args.output_dir/'architecture_comparison.svg','Architectures: validation log loss',
         [('1 small; 2 deeper; 3 deeper + dropout',[1,2,3],[r['log_loss'] for r in experiments])],
         'Architecture (see legend)','Validation log loss')
    environment={'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,
                 'torch':torch.__version__,'platform':platform.platform(),'processor':platform.processor(),
                 'logical_cpus':os.cpu_count(),'torch_threads':torch.get_num_threads(),'device':'CPU',
                 'command_arguments':sys.argv,'script_sha256':digest(__file__),
                 'runtime_seconds':time.perf_counter()-started,'test_positive_count':int(test.label.sum())}
    write_json(args.output_dir/'environment.json',environment)
    lines=['# Neural CTR results','',f"Selected **{winner['name']}**, epoch {winner['best_epoch']}, validation-F1 threshold **{threshold:.2f}**.",'',
           '| Split | Model | ROC-AUC | PR-AUC (AP) | Accuracy | Log loss | F1 | Precision | Recall |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in results:
        lines.append('| '+row['split']+' | '+row['model']+' | '+' | '.join(f"{row[key]:.6f}" for key in ['roc_auc','pr_auc_ap','accuracy','log_loss','f1','precision','recall'])+' |')
    lines+=['','AP is the primary PR-AUC convention; trapezoidal PR-AUC is also recorded in CSV. Threshold-free scores are shared between threshold rows.',
            '', '## Architecture experiments','','| Model | Hidden layers | Dropout | Best epoch | Validation loss | Validation AP | Seconds |','|---|---|---:|---:|---:|---:|---:|']
    for row in experiments:
        lines.append(f"| {row['name']} | {row['hidden_layers']} | {row['dropout']} | {row['best_epoch']} | {row['log_loss']:.6f} | {row['pr_auc_ap']:.6f} | {row['runtime_seconds']:.2f} |")
    for filename in ['architecture_comparison','small_learning','deeper_learning','deeper_dropout_learning','validation_reliability','test_reliability','test_precision_recall']:
        lines+=['',f'![{filename}]({filename}.svg)']
    (args.output_dir/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(results,indent=2),flush=True)
    print(f"Completed in {environment['runtime_seconds']:.1f}s",flush=True)


if __name__=='__main__':
    main()
