"""Own DLRM: bottom MLP, categorical embeddings, explicit dots, top MLP.

Imports unchanged Task 2 data/metric helpers, never its network or weights.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import log_loss, roc_auc_score, precision_recall_curve
from sklearn.model_selection import train_test_split
import torch
from torch import nn

CTR_DIRECTORY = Path(__file__).resolve().parent.parent / '02_NeuralCTR'
sys.path.insert(0, str(CTR_DIRECTORY))
from run_ctr import (FEATURES, NUMERIC, CATEGORICAL, Preprocessor, load_frame,
                     seed_everything, probabilities, score, choose_threshold,
                     digest, write_csv, write_json, plot)


class DotInteraction(nn.Module):
    """One dot product per DISTINCT unordered feature pair, in stable lower-triangle order."""
    def __init__(self, feature_count):
        super().__init__()
        rows, columns = torch.tril_indices(feature_count, feature_count, offset=-1)
        self.register_buffer('rows', rows)
        self.register_buffer('columns', columns)
        self.feature_count = feature_count

    def forward(self, features):
        # features: [batch, feature_count, embedding_dimension]
        if features.ndim != 3 or features.shape[1] != self.feature_count:
            raise ValueError('Interaction expects [batch, configured feature count, dimension].')
        gram = torch.bmm(features, features.transpose(1, 2))
        # No diagonal/self-interactions and no symmetric duplicates.
        return gram[:, self.rows, self.columns]


class DLRM(nn.Module):
    def __init__(self, cardinalities, dimension=4, interaction='dot', prior=.032):
        super().__init__()
        if interaction not in ('dot', 'concat'):
            raise ValueError('interaction must be dot or concat.')
        self.mode = interaction
        self.dimension = dimension
        self.feature_count = len(cardinalities) + 1
        # 13 processed numeric values + the 13 Task 2 missing indicators.
        self.bottom_mlp = nn.Sequential(nn.Linear(26, 32), nn.ReLU(),
                                        nn.Linear(32, dimension), nn.ReLU())
        self.embeddings = nn.ModuleList([nn.Embedding(count, dimension) for count in cardinalities])
        # Initialize before mode-dependent top layers so dot/concat share identical bottom/embedding starts.
        for table in self.embeddings:
            nn.init.normal_(table.weight, mean=0., std=.05)
        self.interaction = DotInteraction(self.feature_count)
        pairs = self.feature_count * (self.feature_count - 1) // 2
        self.top_input_width = dimension + pairs if interaction == 'dot' else self.feature_count * dimension
        self.top_mlp = nn.Sequential(nn.Linear(self.top_input_width, 64), nn.ReLU(),
                                     nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
        nn.init.constant_(self.top_mlp[-1].bias, float(np.log(prior/(1-prior))))

    def combined_features(self, numeric, categorical):
        dense = self.bottom_mlp(numeric)  # [batch, d], same dimension as each embedding.
        vectors = [dense] + [table(categorical[:, i]) for i, table in enumerate(self.embeddings)]
        features = torch.stack(vectors, dim=1)  # [batch, 27, d]
        if self.mode == 'dot':
            interactions = self.interaction(features)  # [batch, 351]
            return torch.cat([dense, interactions], dim=1)  # Dense skip path is essential.
        # Ablation keeps categorical information but replaces explicit dots with concatenation.
        return features.flatten(start_dim=1)

    def forward(self, numeric, categorical):
        return self.top_mlp(self.combined_features(numeric, categorical)).squeeze(1)


def model_cost(model, batch_size=512):
    parameters = sum(parameter.numel() for parameter in model.parameters())
    embeddings = sum(parameter.numel() for parameter in model.embeddings.parameters())
    # Float32 weights + gradients + two Adam moments; excludes activations/allocator overhead.
    return {'parameters': parameters, 'embedding_parameters': embeddings,
            'parameter_bytes': parameters * 4,
            'weights_gradients_adam_bytes_estimate': parameters * 16,
            'gram_tensor_bytes_per_batch': batch_size * model.feature_count**2 * 4 if model.mode == 'dot' else 0,
            'top_input_width': model.top_input_width}


def train_model(train, validation, cardinalities, config, max_epochs=25, patience=4):
    seed_everything(2026)
    model = DLRM(cardinalities, config['dimension'], config['interaction'], float(train[2].mean()))
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=1e-5)
    criterion = nn.BCEWithLogitsLoss()
    generator = torch.Generator().manual_seed(2026)
    best_loss, best_epoch, stale = float('inf'), 0, 0
    best_state = None
    history = []
    started = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = torch.randperm(len(train[2]), generator=generator)
        summed_loss = 0.
        for indices in order.split(512):
            numeric, categorical, target = [tensor[indices] for tensor in train]
            optimizer.zero_grad()
            logits = model(numeric, categorical)  # Bottom -> embeddings/dots -> top.
            loss = criterion(logits, target)  # Sigmoid is handled stably within BCE.
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss; stop rather than report invalid metrics.')
            loss.backward()  # Chain rule includes bmm and embedding lookups.
            optimizer.step()
            summed_loss += loss.item() * len(indices)
        train_p = probabilities(model, train)
        val_p = probabilities(model, validation)
        train_loss = float(log_loss(train[2].numpy(), train_p, labels=[0,1]))
        val_loss = float(log_loss(validation[2].numpy(), val_p, labels=[0,1]))
        history.append({'epoch': epoch, 'batch_training_bce': summed_loss/len(train[2]),
                        'training_log_loss': train_loss, 'validation_log_loss': val_loss,
                        'validation_roc_auc': float(roc_auc_score(validation[2].numpy(), val_p)),
                        'runtime_seconds': time.perf_counter()-started})
        if val_loss < best_loss:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        print(f"{config['name']} epoch={epoch} train={train_loss:.5f} val={val_loss:.5f}", flush=True)
        if stale >= patience:
            break
    model.load_state_dict(best_state)
    return model, history, best_epoch, time.perf_counter()-started


def prepare(data_dir, ctr_artifacts, output, artifacts):
    """Re-fit on the same training split, then verify exact equality with Task 2 artifacts."""
    source = load_frame(data_dir/'train.csv')
    test = load_frame(data_dir/'test.csv')
    prior_audit = json.loads((CTR_DIRECTORY/'results/data_audit.json').read_text())
    for filename in ('train.csv','test.csv'):
        if digest(data_dir/filename) != prior_audit['files'][filename]:
            raise ValueError('Input changed since Neural CTR; comparison would not be fair.')
    train_ids, val_ids = train_test_split(np.arange(len(source)),test_size=.2,stratify=source.label,random_state=2026)
    prior_indices = np.load(ctr_artifacts/'split_indices.npz')
    if not (np.array_equal(train_ids,prior_indices['train']) and np.array_equal(val_ids,prior_indices['validation'])):
        raise ValueError('Split differs from the completed Neural CTR run.')
    train, val = source.iloc[train_ids], source.iloc[val_ids]
    preprocessing = Preprocessor().fit(train)
    prior_preprocessing = json.loads((ctr_artifacts/'preprocessing.json').read_text())
    if preprocessing.export() != prior_preprocessing:
        raise ValueError('Preprocessing differs from the completed Neural CTR run.')
    frames = [('train',train),('validation',val),('test',test)]
    hashes = [set(pd.util.hash_pandas_object(frame[FEATURES],index=False)) for _,frame in frames]
    if any(hashes[i]&hashes[j] for i,j in ((0,1),(0,2),(1,2))):
        raise ValueError('Feature overlap across splits.')
    for name, frame in frames:
        if frame[FEATURES].duplicated().any():
            raise ValueError(f'Duplicate feature rows in {name}.')
    tensors = [preprocessing.transform(frame) for _,frame in frames]
    write_json(artifacts/'preprocessing.json',preprocessing.export())
    np.savez(artifacts/'split_indices.npz',train=train_ids,validation=val_ids)
    audit = {'source_sha256':prior_audit['files'],'same_split_as_neural_ctr':True,
             'same_preprocessing_as_neural_ctr':True,'seed':2026,
             'split_counts':{name:len(frame) for name,frame in frames},
             'training_clicks':int(train.label.sum()),'training_prevalence':float(train.label.mean()),
             'validation_clicks':int(val.label.sum()),'duplicate_feature_rows':0,'cross_split_overlaps':0,
             'preprocessing_helper_sha256':digest(CTR_DIRECTORY/'run_ctr.py')}
    write_json(output/'data_audit.json',audit)
    return tensors, [len(v)+2 for v in preprocessing.vocabularies]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--ctr-artifacts-dir',type=Path,required=True)
    parser.add_argument('--artifacts-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,default=Path(__file__).parent/'results')
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[4]
    if args.artifacts_dir.resolve().is_relative_to(repo):
        parser.error('Put model artifacts outside the recruitment repository.')
    for directory in (args.artifacts_dir,args.output_dir):
        if directory.exists() and any(directory.iterdir()):
            parser.error(f'Preserving previous run: choose an empty directory instead of {directory}')
        directory.mkdir(parents=True,exist_ok=True)
    started = time.perf_counter()
    seed_everything(2026)
    (train,val,test), cardinalities = prepare(args.data_dir,args.ctr_artifacts_dir,args.output_dir,args.artifacts_dir)
    configs = [{'name':'dot_d4','dimension':4,'interaction':'dot'},
               {'name':'dot_d8','dimension':8,'interaction':'dot'},
               {'name':'concat_d4_ablation','dimension':4,'interaction':'concat'}]
    experiments = []
    best_model, winner = None, None
    for config in configs:
        model, history, best_epoch, runtime = train_model(train,val,cardinalities,config)
        val_p = probabilities(model,val)
        row = {**config,**score(val[2].numpy(),val_p),**model_cost(model),
               'best_epoch':best_epoch,'epochs_run':len(history),'runtime_seconds':runtime,
               'selected_epoch_training_loss':history[best_epoch-1]['training_log_loss'],
               'last_training_loss':history[-1]['training_log_loss'],
               'last_validation_loss':history[-1]['validation_log_loss']}
        experiments.append(row)
        # The concat model is a diagnostic ablation, not a candidate for the required DLRM.
        if config['interaction']=='dot' and (winner is None or row['log_loss']<winner['log_loss']):
            winner,best_model = row,model
        write_csv(args.output_dir/(config['name']+'_history.csv'),history)
        plot(args.output_dir/(config['name']+'_learning.svg'),config['name']+': learning curves',
             [('Train',[r['epoch'] for r in history],[r['training_log_loss'] for r in history]),
              ('Validation',[r['epoch'] for r in history],[r['validation_log_loss'] for r in history])],'Epoch','Log loss')
    val_p = probabilities(best_model,val)
    threshold = choose_threshold(val[2].numpy(),val_p)
    selected = {'configuration':winner,'threshold':threshold,'selection_rule':'minimum validation log loss among dot-product DLRMs',
                'ablation_not_eligible_for_final_dlrm':True,'seed':2026,'optimizer':'Adam','learning_rate':.001,
                'weight_decay':1e-5,'batch_size':512,'max_epochs':25,'patience':4,
                'threshold_rule':'maximum validation F1 on grid 0.01..0.99; lowest threshold breaks ties'}
    write_json(args.output_dir/'selected_configuration.json',selected)
    write_csv(args.output_dir/'validation_experiments.csv',experiments)
    torch.save(best_model.state_dict(),args.artifacts_dir/'selected_weights.pt')
    # Reload saved weights and check validation predictions BEFORE touching final test metrics.
    reloaded = DLRM(cardinalities,winner['dimension'],'dot',float(train[2].mean()))
    reloaded.load_state_dict(torch.load(args.artifacts_dir/'selected_weights.pt',weights_only=True))
    np.testing.assert_array_equal(val_p,probabilities(reloaded,val))
    # One final test inference call; no unselected configuration is evaluated on test.
    prediction_started = time.perf_counter()
    test_p = probabilities(best_model,test)
    test_prediction_seconds = time.perf_counter()-prediction_started
    results = []
    for split, tensors, p in [('validation',val,val_p),('test',test,test_p)]:
        y=tensors[2].numpy()
        for label,t in [('DLRM_at_0.5',.5),('DLRM_at_validation_F1_threshold',threshold)]:
            results.append({'split':split,'model':label,**score(y,p,t)})
        bins=[]
        for indices in np.array_split(np.argsort(p),10):
            bins.append({'n':len(indices),'mean_probability':float(p[indices].mean()),'observed_click_rate':float(y[indices].mean())})
        write_csv(args.output_dir/(split+'_calibration.csv'),bins)
        upper=max(max(row['mean_probability'],row['observed_click_rate']) for row in bins)*1.1
        plot(args.output_dir/(split+'_reliability.svg'),split+': reliability (equal-count bins)',
             [('DLRM',[r['mean_probability'] for r in bins],[r['observed_click_rate'] for r in bins]),
              ('Perfect calibration',[0,upper],[0,upper])],'Mean predicted click probability','Observed click fraction')
        precision,recall,_=precision_recall_curve(y,p)
        keep=np.unique(np.linspace(0,len(recall)-1,min(400,len(recall))).astype(int))
        plot(args.output_dir/(split+'_precision_recall.svg'),split+': precision-recall',
             [('DLRM',recall[keep].tolist(),precision[keep].tolist()),
              ('Click prevalence',[0,1],[float(y.mean())]*2)],'Recall','Precision',True)
    write_csv(args.output_dir/'comparison.csv',results)
    # Import completed results only; do not train or run earlier models again.
    ctr_results = pd.read_csv(CTR_DIRECTORY/'results/comparison.csv').to_dict('records')
    ctr_final = [row for row in ctr_results if row['model']=='selected_at_validation_F1_threshold']
    for row in ctr_final:
        row['model']='NeuralCTR_recorded'
    cross_task = ctr_final + [row for row in results if row['model']=='DLRM_at_validation_F1_threshold']
    write_csv(args.output_dir/'ctr_vs_dlrm.csv',cross_task)
    plot(args.output_dir/'ablation.svg','Validation loss: DLRM and ablation',
         [('1 dot d4; 2 dot d8; 3 concat d4',[1,2,3],[r['log_loss'] for r in experiments])],'Configuration','Validation log loss')
    environment = {'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,
                   'torch':torch.__version__,'device':'CPU float32','torch_threads':torch.get_num_threads(),
                   'processor':platform.processor(),'platform':platform.platform(),'logical_cpus':os.cpu_count(),
                   'script_sha256':digest(__file__),'command_arguments':sys.argv,
                   'runtime_seconds':time.perf_counter()-started,'selected_test_prediction_seconds':test_prediction_seconds,
                   'checkpoint_reload_validation_exact_match':True}
    write_json(args.output_dir/'environment.json',environment)
    lines=['# DLRM results','',f"Selected {winner['name']}, epoch {winner['best_epoch']}, threshold {threshold:.2f}.",'',
           '| Split | Model | ROC-AUC | AP | Log loss | Accuracy | F1 | Precision | Recall |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in cross_task:
        lines.append('| '+row['split']+' | '+row['model']+' | '+' | '.join(f"{row[k]:.6f}" for k in ['roc_auc','pr_auc_ap','log_loss','accuracy','f1','precision','recall'])+' |')
    lines += ['', 'Thresholds are selected separately on validation with the same policy. All threshold-0.5 metrics and trapezoidal PR-AUC are also in comparison.csv.',
              '', '| Experiment | Best epoch | Validation loss | Validation AUC | Parameters | Seconds |',
              '|---|---:|---:|---:|---:|---:|']
    for row in experiments:
        lines.append(f"| {row['name']} | {row['best_epoch']} | {row['log_loss']:.6f} | {row['roc_auc']:.6f} | {row['parameters']} | {row['runtime_seconds']:.2f} |")
    for name in ['ablation','dot_d4_learning','dot_d8_learning','concat_d4_ablation_learning','test_reliability','test_precision_recall']:
        lines += ['',f'![{name}]({name}.svg)']
    (args.output_dir/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(results,indent=2),flush=True)
    print(f"Completed in {environment['runtime_seconds']:.1f}s",flush=True)


if __name__=='__main__':
    main()
