"""Synthetic tests produce no research performance claims."""
from pathlib import Path
import tempfile,unittest
import numpy as np
import torch
from unittest.mock import patch
from types import SimpleNamespace
from .core import read_json,save_json,seed_all,sha
from .model import MODELS,NormalReferenceClassifier
from .data import oracle_plan,fit_apply_rr_clipping,ReferenceDataset,read_meta
from .rr import add_history,prepare_rr_features,FEATURES
from .testing import synthetic_split
from .engine import train_until,evaluate,component_hashes
from .report import generate,pilot_report

def config():
    c=read_json(Path(__file__).parent/'config.json')
    c.update(batch_size=8,evaluation_batch_size=16,pilot_epochs=1,max_epochs=2,device='cpu',cpu_threads=1)
    return c

def setUpModule(): seed_all(42,1)

def fixture(root,c):
    (root/'reports').mkdir(exist_ok=True)
    for split,record in [('train','101'),('validation','108'),('test','100')]:
        synthetic_split(root/'inputs'/'B'/split,split,beats=20,records=(record,))
    fit_apply_rr_clipping(root,c); prepare_rr_features(root,c)
    save_json(root/'RUN.json',dict(identity='SYNTHETIC_ONLY',synthetic=True))

class Tests(unittest.TestCase):
    def test_shapes_and_gradient(self):
        hashes=[]
        for name in MODELS:
            model=NormalReferenceClassifier(name,config()); hashes.append(component_hashes(model))
            x=torch.randn(4,1,280,requires_grad=True); n=torch.randn(2,5,1,280,requires_grad=True); trace={}
            y=model(x,n,torch.tensor([0,1,0,1]),torch.ones(4,len(FEATURES[name])),trace)
            self.assertEqual(tuple(y.shape),(4,3)); self.assertEqual(trace['features'].shape[-1],512+len(FEATURES[name]))
            torch.nn.functional.cross_entropy(y,torch.tensor([0,1,2,1])).backward()
            self.assertGreater(float(n.grad.abs().sum()),0); self.assertGreater(float(x.grad.abs().sum()),0)
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
            self.assertEqual(model.specification()['parameter_count'],{'R0':117891,'R1':118019,'R2':118531}[name])
        self.assertEqual(len({h['CNN'] for h in hashes}),1); self.assertEqual(len({h['MLP_output'] for h in hashes}),1)

    def test_existing_M1_exact_R0(self):
        try:
            from patient_attention_rr.model import NormalReferenceClassifier as Old
        except ModuleNotFoundError:
            self.skipTest('Original M1 source not installed; parity was verified in the build workspace')
        a=Old('M1',config()); b=NormalReferenceClassifier('R0',config())
        for key,value in a.state_dict().items(): torch.testing.assert_close(value,b.state_dict()[key],rtol=0,atol=0)
        x=torch.randn(3,1,280); n=torch.randn(1,5,1,280); mapping=torch.zeros(3,dtype=torch.long); rr=torch.ones(3,2)
        torch.testing.assert_close(a(x,n,mapping,rr),b(x,n,mapping,rr),rtol=0,atol=0)

    def test_history_past_only_and_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            m=synthetic_split(Path(tmp)/'data',records=('101',),beats=18)
            m.rpeak_sample=np.cumsum(np.arange(18)*5+200)
            m,ss,_=oracle_plan(m); h=add_history(m,ss,1e-6)
            t=h[h.evaluation_eligible].index[0]
            self.assertEqual(h.loc[t,'rr_history_4_beat_id'],h.loc[t,'beat_id'])
            self.assertEqual(h.loc[t,'rr_history_0_beat_id'],h.loc[t-4,'beat_id'])
            future=m.copy(); future.loc[t+1:,'rpeak_sample']+=9999
            future,s2,_=oracle_plan(future); hf=add_history(future,s2,1e-6)
            for j in range(5): self.assertEqual(h.loc[t,f'rr_history_{j}_normalized_raw'],hf.loc[t,f'rr_history_{j}_normalized_raw'])
            m.loc[9:,'continuity_segment_id']='break'
            cut,s3,_=oracle_plan(m)
            self.assertFalse(cut.loc[9:,'evaluation_eligible'].any())

    def test_train_only_clipping_same_ids_idempotence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); c=config(); fixture(root,c)
            before=read_json(root/'rr_feature_policy.json')
            prepare_rr_features(root,c)
            self.assertEqual(before,read_json(root/'rr_feature_policy.json'))
            with ReferenceDataset(root/'inputs'/'B'/'train') as data:
                ids=data.targets.copy()
                for name in MODELS:
                    data.rr_variant=name; batch=next(iter(data.loader(8)))
                    self.assertEqual(batch['rr'].shape,(8,len(FEATURES[name]))); np.testing.assert_equal(data.targets,ids)
                m=data.meta.iloc[data.targets]
                np.testing.assert_allclose(m.rr_history_4_normalized_clipped,m.rr_ratio_normal,rtol=0,atol=1e-12)

    def test_training_resume_evaluation_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); c=config(); fixture(root,c)
            for name in MODELS:
                train_until(root,name,c,torch.device('cpu'),'pilot')
                train_until(root,name,c,torch.device('cpu'),'main')
                history=root/'experiments'/name/'train_history.csv'; original=sha(history)
                train_until(root,name,c,torch.device('cpu'),'main'); self.assertEqual(sha(history),original)
                for split in ['validation','test']: evaluate(root,name,c,torch.device('cpu'),split)
            generate(root); self.assertEqual(read_json(root/'reports'/'same_test_ids_verified.json')['status'],'PASS')
            self.assertTrue((root/'reports'/'comparison_summary.html').exists())
            self.assertTrue((root/'reports'/'R2_changed_predictions_vs_R0.csv').exists())
            self.assertEqual(pilot_report(root,c)['status'],'PASS')

    def test_all_stages_enabled(self):
        c=read_json(Path(__file__).parent/'config.json')
        self.assertTrue(all(c['execution'].values())); self.assertEqual(c['pilot_epochs'],3)

    def test_auto_stage_order_and_fail_stop(self):
        from .workflow import auto_run
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); project=root/'project'; project.mkdir(); workspace=project/'research'
            args=SimpleNamespace(run_dir=str(root/'run'),new_run=False,config=None,phase1=None,raw=None,baseline=None,grid=None)
            c=config(); seen=[]
            def stage(argv): seen.append(next(a for a in argv if a in ['--prepare','--smoke','--pilot','--train','--evaluate','--report']))
            with patch('rr_feature_ablation.workflow.main',side_effect=stage): auto_run(args,c,project,workspace)
            self.assertEqual(seen,['--prepare','--smoke','--pilot','--train','--evaluate','--report'])
            args.run_dir=str(root/'failure')
            def failure(argv):
                if '--pilot' in argv: raise RuntimeError('deliberate diagnostic failure')
            with patch('rr_feature_ablation.workflow.main',side_effect=failure):
                with self.assertRaisesRegex(RuntimeError,'deliberate'): auto_run(args,c,project,workspace)
            self.assertEqual(read_json(Path(args.run_dir)/'AUTO_RUN_ERROR.json')['status'],'FAILED')

if __name__=='__main__': unittest.main(verbosity=2)
