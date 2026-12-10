"""Independent checks of saved runs, split membership, selection and metrics."""
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import nbformat
import joblib
from ml_core import (ROOT, OUT, MODELS, CONFIG, FEATURES, SmallCNN, load_data,
                     prepare_images, predict_cnn, sha, dump)


def manual_f1(y, prediction, labels):
    values=[]
    y=np.asarray(y);prediction=np.asarray(prediction)
    for label in labels:
        tp=np.sum((y==label)&(prediction==label))
        fp=np.sum((y!=label)&(prediction==label))
        fn=np.sum((y==label)&(prediction!=label))
        denominator=2*tp+fp+fn
        values.append(2*tp/denominator if denominator else 0.)
    return float(np.mean(values))


def validate(check_notebook=False):
    frame,classes,common_ids=load_data()
    ex=pd.read_csv(OUT/'experiments.csv')
    selection=json.loads((OUT/'selection.json').read_text())
    protocol=json.loads((OUT/'protocol.json').read_text())
    assert protocol['core_sha256']==sha(ROOT/'scripts/ml_core.py')
    assert protocol['manifest_sha256']==sha(ROOT/'splits/manifest.csv')
    assert protocol['config']==CONFIG
    assert len(ex)==28 and ex.run_id.is_unique
    assert set(ex.seed)==set(CONFIG['seeds'])
    assert ex.epochs.eq(CONFIG['epochs']).all()
    assert ex.parameters.eq(26166).all()
    assert len(frame)==56715
    indexed=frame.set_index('image_id')
    assert frame.groupby('group_id').split.nunique().max()==1
    assert manual_f1([0,1],[0,37],[0,1])==.5  # outside-common prediction must be an error
    seed_subsets={}
    for row in ex.itertuples():
        folder=OUT/'runs'/row.run_id
        result=json.loads((folder/'result.json').read_text())
        assert result['fingerprint']['core_sha256']==protocol['core_sha256']
        assert result['fingerprint']['config_sha256']==sha(ROOT/'configs/ml.json')
        ids=pd.read_csv(folder/'train_ids.csv').image_id
        assert ids.is_unique and len(ids)==row.train_n
        actual=indexed.loc[ids]
        assert actual.split.eq('train').all() and actual.target.nunique()==38
        # A selected group is kept whole within the original train split.
        group_sizes=frame[frame.split.eq('train')].groupby('group_id').size()
        selected_sizes=actual.groupby('group_id').size()
        assert selected_sizes.equals(group_sizes.loc[selected_sizes.index])
        if row.augmentation=='none' and row.learning_rate==selection['learning_rate']:
            seed_subsets[(row.seed,row.fraction)]=set(ids)
        h=pd.read_csv(folder/'history.csv')
        assert h.epoch.tolist()==list(range(1,CONFIG['epochs']+1))
        assert np.isfinite(h.to_numpy(dtype=float)).all()
        assert row.best_epoch==int(h.loc[h.field_dev_macro_f1.idxmax(),'epoch'])
        assert np.isclose(row.field_dev_macro_f1,h.field_dev_macro_f1.max())
        predictions=np.load(folder/'dev_predictions.npz')
        for split,prefix in [('field_dev','field_dev'),('val','val')]:
            inds=predictions[prefix+'_ids'];prob=predictions[prefix+'_prob']
            part=frame.iloc[inds]
            assert part.split.eq(split).all()
            expected=frame.index[frame.split.eq(split) & (frame.common_primary if split=='field_dev' else True)].to_numpy()
            assert np.array_equal(inds,expected)
            assert prob.shape==(len(inds),38)
            assert np.isfinite(prob).all() and (prob>=0).all()
            assert np.allclose(prob.sum(1),1,atol=2e-5)
            mask=part.common_primary.to_numpy()
            metric=manual_f1(part.target.to_numpy()[mask],prob.argmax(1)[mask],common_ids)
            expected_metric=(row.field_dev_macro_f1 if split=='field_dev' else h.loc[h.epoch.eq(row.best_epoch),'val_common_macro_f1'].iloc[0])
            assert np.isclose(metric,expected_metric)
        checkpoint=torch.load(MODELS/f'{row.run_id}.pt',map_location='cpu',weights_only=True)
        model=SmallCNN();model.load_state_dict(checkpoint['state_dict'])
        assert checkpoint['classes']==classes
        assert all(torch.isfinite(v).all() for v in checkpoint['state_dict'].values())
    for seed in CONFIG['seeds']:
        for smaller,larger in zip(CONFIG['fractions'][:-1],CONFIG['fractions'][1:]):
            assert seed_subsets[(seed,smaller)]<=seed_subsets[(seed,larger)]
    chosen_lr=selection['learning_rate']
    pilot=ex[ex.seed.eq(42)&ex.fraction.eq(1.)&ex.augmentation.eq('none')]
    assert chosen_lr==pilot.loc[pilot.field_dev_macro_f1.idxmax(),'learning_rate']
    ablation=ex[ex.fraction.eq(1.)&ex.learning_rate.eq(chosen_lr)]
    assert ablation.groupby('augmentation').size().eq(3).all()
    means=ablation.groupby('augmentation').field_dev_macro_f1.mean().reindex(CONFIG['augmentations'])
    assert selection['augmentation']==means.idxmax()
    grid=pd.read_csv(OUT/'classical_search.csv')
    for family in ['logistic','knn']:
        assert np.isclose(selection['classical'][family]['field_dev_macro_f1'],grid[grid.model.eq(family)].field_dev_macro_f1.max())
        fitted=joblib.load(MODELS/f'{family}.joblib')
        scaler=fitted.steps[0][1]
        train_features=frame.loc[frame.split.eq('train'),FEATURES].to_numpy(dtype=float)
        assert scaler.n_samples_seen_==len(train_features)
        assert np.allclose(scaler.mean_,train_features.mean(axis=0))
        assert np.allclose(scaler.var_,train_features.var(axis=0))
    tests=pd.read_csv(OUT/'test_metrics.csv')
    assert set(tests[tests.model.eq('cnn')].run_id)==set(selection['run_ids'])
    for row in tests.itertuples():
        if row.model=='majority':
            target_frame=frame[frame.split.eq(row.split)]
            if row.scope=='common':target_frame=target_frame[target_frame.common_primary]
            y=target_frame.target.to_numpy()
            pred=np.full(len(y),frame[frame.split.eq('train')].target.mode().iloc[0])
        else:
            part=pd.read_csv(OUT/'predictions'/f'{row.run_id}_{row.split}.csv')
            assert part.image_id.is_unique
            expected=frame[frame.split.eq(row.split)]
            if row.split=='field_test':expected=expected[expected.common_primary]
            assert set(part.image_id)==set(expected.image_id)
            assert part.target.tolist()==indexed.loc[part.image_id].target.tolist()
            assert part.pred.between(0,37).all()
            if row.scope=='common':part=part[part.common_primary.astype(str).str.lower().eq('true')]
            y,pred=part.target.to_numpy(),part.pred.to_numpy()
        labels=common_ids if row.scope=='common' else list(range(38))
        assert row.n==len(y)
        assert np.isclose(row.macro_f1,manual_f1(y,pred,labels))
        assert np.isclose(row.accuracy,(y==pred).mean())
    assert tests[tests.scope.eq('common')&tests.split.eq('field_test')].n.eq(192).all()
    assert tests[tests.scope.eq('common')&tests.split.eq('test')].n.eq(4385).all()
    # Reload the selected weights and reproduce stored predictions on another device.
    # One example per target class checks both the checkpoint and the class order.
    images=prepare_images(frame)
    torch.set_num_threads(4)
    id_to_index=pd.Series(frame.index, index=frame.image_id)
    reproduced=0
    for run_id in selection['run_ids']:
        checkpoint=torch.load(MODELS/f'{run_id}.pt',map_location='cpu',weights_only=True)
        model=SmallCNN();model.load_state_dict(checkpoint['state_dict'])
        for split in ['test','field_test']:
            saved=pd.read_csv(OUT/'predictions'/f'{run_id}_{split}.csv')
            sample=saved.groupby('target',sort=True).head(1)
            ids=id_to_index.loc[sample.image_id].to_numpy()
            prob=predict_cnn(model,images,ids,'cpu')
            assert np.array_equal(prob.argmax(1),sample.pred.to_numpy())
            assert np.allclose(prob.max(1),sample.confidence,atol=5e-4)
            assert np.allclose(prob[np.arange(len(sample)),sample.target.to_numpy()],
                               sample.true_probability,atol=5e-4)
            reproduced+=len(sample)
    if check_notebook:
        notebook=nbformat.read(ROOT/'ML.ipynb',as_version=4);nbformat.validate(notebook)
        cells=[c for c in notebook.cells if c.cell_type=='code']
        assert all(c.execution_count is not None for c in cells)
        assert not any(o.output_type=='error' for c in cells for o in c.outputs)
        assert sum(any(k.startswith('image/') for k in o.get('data',{})) for c in cells for o in c.outputs)>=8
    report={'status':'passed','cnn_runs':len(ex),'classical_configurations':len(grid),
            'train_images':int(frame.split.eq('train').sum()),'test_field_common_images':192,
            'metric':'macro_f1_common_23','metric_status':CONFIG['metric_status'],
            'core_sha256':protocol['core_sha256'],'manifest_sha256':protocol['manifest_sha256'],
            'notebook_outputs_checked':check_notebook,
            'cpu_checkpoint_predictions_reproduced':reproduced}
    dump(OUT/'validation.json',report)
    return report


if __name__=='__main__':
    print(json.dumps(validate(check_notebook=True),ensure_ascii=False,indent=2))
