import io
from contextlib import redirect_stdout
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from .core import read_json,save_json,seed_all,sha
from .model import NormalReferenceClassifier
from .data import oracle_plan,ReferenceDataset,prepare_split
from .engine import train_until,evaluate,common_initial_hash,component_hashes,weights_from_train,predict,pilot_diagnostics
from .storage import load_checkpoint,verify_evaluation
from .data import fit_apply_rr_clipping
from .testing import synthetic_split


def config():
    c=read_json(Path(__file__).parent/'config.json')
    c.update(batch_size=8,evaluation_batch_size=16,normal_cache_batch_size=4,pilot_epochs=1,max_epochs=2,cpu_threads=1,device='cpu')
    return c


def setUpModule(): seed_all(42,1)


class ModelTests(unittest.TestCase):
    def setUp(self): seed_all(42,1)

    def test_shapes_gradients_parameters_and_unique_normal_encoding(self):
        c=config(); initial=[]; components=[]
        for name in ['M0','M1','M2']:
            seed_all(42,1); model=NormalReferenceClassifier(name,c); initial.append(common_initial_hash(model)); components.append(component_hashes(model))
            x=torch.randn(4,1,280,requires_grad=True); n=torch.randn(2,5,1,280,requires_grad=True)
            trace={}; output=model(x,n,torch.tensor([0,0,1,1]),torch.ones(4,2),trace)
            self.assertEqual(tuple(output.shape),(4,3)); self.assertEqual(tuple(trace['features'].shape),(4,130 if name=='M0' else 514))
            self.assertEqual(trace['cnn_encoded_waveforms'],4 if name=='M0' else 14)
            torch.nn.functional.cross_entropy(output,torch.tensor([0,1,2,1])).backward()
            if name=='M0': self.assertIsNone(n.grad)
            else: self.assertGreater(float(n.grad.abs().sum()),0.)
            self.assertGreater(float(x.grad.abs().sum()),0.)
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
            self.assertFalse(any(isinstance(m,(torch.nn.GRUCell,torch.nn.GRU,torch.nn.TransformerEncoder)) for m in model.modules()))
            expected={'M0':68739,'M1':117891,'M2':150659}[name]
            self.assertEqual(model.specification()['parameter_count'],expected)
            if name=='M2':
                self.assertEqual(tuple(trace['head_weights'].shape),(4,4,5))
                self.assertGreater(float(model.attention.query.weight.grad.abs().sum()),0.)
                self.assertGreater(float(model.attention.key.weight.grad.abs().sum()),0.)
                reference=torch.einsum('bk,bkd->bd',trace['attention_weights'],trace['normal_embeddings'])
                torch.testing.assert_close(reference,trace['reference'])
            if name!='M0':
                torch.testing.assert_close(trace['difference'],(trace['current_embedding']-trace['reference']).abs())
                torch.testing.assert_close(trace['signed_difference'],trace['current_embedding']-trace['reference'])
        self.assertEqual(initial[1],initial[2])
        self.assertEqual(len({c['CNN'] for c in components}),1)
        self.assertEqual(len({c['MLP_output'] for c in components}),1)

    def test_reference_permutation_and_normalized_weights(self):
        model=NormalReferenceClassifier('M2',config()).eval()
        x=torch.randn(3,1,280); n=torch.randn(2,5,1,280); mapping=torch.tensor([0,1,0]); rr=torch.ones(3,2)
        a={}; b={}; p=model(x,n,mapping,rr,a)
        permutation=torch.tensor([2,4,0,1,3]); q=model(x,n[:,permutation],mapping,rr,b)
        torch.testing.assert_close(p,q,atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(a['attention_weights'].sum(1),torch.ones(3))
        # Equal keys can yield uniform attention even for a very different Query: not an anomaly probability.
        emb=torch.randn(3,128)*100; same=torch.randn(3,1,128).expand(-1,5,-1)
        trace={}; model.classify_embeddings(emb,same,rr,trace)
        torch.testing.assert_close(trace['attention_weights'],torch.full((3,5),.2))

    def test_recomputed_reference_graph_across_optimizer_steps(self):
        model=NormalReferenceClassifier('M2',config()); opt=torch.optim.AdamW(model.parameters(),lr=.0003)
        for _ in range(2):
            opt.zero_grad(); x=torch.randn(4,1,280); n=torch.randn(1,5,1,280,requires_grad=True)
            loss=model(x,n,torch.zeros(4,dtype=torch.long),torch.ones(4,2)).square().mean()
            loss.backward(); self.assertGreater(float(n.grad.abs().sum()),0.); opt.step()


class DataTests(unittest.TestCase):
    def test_relative_RR_uses_previous_interval_and_initial_median(self):
        with tempfile.TemporaryDirectory() as directory:
            m=synthetic_split(directory,beats=12,records=('101',))
            intervals=np.array([360,720,360,1440,180,540,360,360,360,360,360])
            m['rpeak_sample']=np.r_[1000,1000+np.cumsum(intervals)]
            updated,sessions,_=oracle_plan(m)
            self.assertEqual(sessions[0]['normal_rr_median'],1.5)
            self.assertAlmostEqual(updated.loc[5,'rr_ratio_prev_raw'],.5/(4+1e-6))
            self.assertAlmostEqual(updated.loc[5,'rr_ratio_normal_raw'],.5/(1.5+1e-6))
            # Later peaks do not influence the current rhythm feature.
            m.loc[7:,'rpeak_sample']+=10000
            future=oracle_plan(m)[0]
            self.assertEqual(updated.loc[5,'rr_ratio_prev_raw'],future.loc[5,'rr_ratio_prev_raw'])

    def test_clipping_fit_only_Train_and_reusable(self):
        import pandas as pd
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for split in ['train','validation','test']: synthetic_split(root/'inputs'/'B'/split,split)
            folder=root/'inputs'/'B'/'test'; m=pd.read_csv(folder/'beats.csv')
            mask=m.evaluation_eligible
            m.loc[mask,'rr_ratio_prev_raw']=1e6
            m.to_csv(folder/'beats.csv',index=False)
            state=read_json(folder/'COMPLETE.json'); state['hashes']['beats.csv']=sha(folder/'beats.csv'); save_json(folder/'COMPLETE.json',state)
            policy=fit_apply_rr_clipping(root,config())
            self.assertEqual(policy['fitted_split'],'train')
            self.assertLess(policy['upper'][0],2.)
            changed=pd.read_csv(folder/'beats.csv')
            self.assertTrue(np.all(changed.loc[mask,'rr_ratio_prev']<=policy['upper'][0]+1e-12))
            self.assertEqual(fit_apply_rr_clipping(root,config()),policy)

    def test_oracle_independent_targets_and_barriers(self):
        with tempfile.TemporaryDirectory() as directory:
            m=synthetic_split(directory,beats=24)
            self.assertEqual(int(m.evaluation_eligible.sum()),38)  # 2*(24-5); no Window15 warm-up
            m.loc[12:23,'original_annotation_order']+=1; m.loc[12:23,'original_beat_order']+=1
            updated,sessions,refs=oracle_plan(m)
            self.assertEqual(len(sessions),3)
            self.assertFalse(sessions[1]['initialized'])
            self.assertEqual(updated.loc[12,'rr_previous_seconds'],0.)
            self.assertEqual(updated.loc[12,'rr_reference_beat_id'],'')
            self.assertTrue(np.all(updated.loc[updated.evaluation_eligible,'rr_previous_seconds']>0))
            self.assertEqual(sessions[0]['target_indices'][0],5)
            self.assertEqual(sessions[0]['normal_rr_median'],1.)

    def test_batch_reference_patient_mapping_and_shared_population(self):
        with tempfile.TemporaryDirectory() as directory:
            synthetic_split(directory)
            with ReferenceDataset(directory) as data:
                batch=data.collate([5,6,29,30])
                self.assertEqual(tuple(batch['reference'].shape),(2,5,1,280))
                self.assertEqual(batch['reference_map'].tolist(),[0,0,1,1])
                torch.testing.assert_close(batch['rr'],torch.ones(4,2),atol=2e-6,rtol=0)
                saved=batch['rr'].clone(); data.meta['rr_previous_seconds']=100000.
                torch.testing.assert_close(data.collate([5,6,29,30])['rr'],saved)
                order=[i for b in data.loader(7,True,torch.Generator().manual_seed(42)) for i in b['indices'].tolist()]
                self.assertEqual(sorted(order),data.targets.tolist())
                w=weights_from_train(data,config(),torch.device('cpu')).numpy()
                y=data.labels[data.targets]; np.testing.assert_allclose(w,len(y)/(3*np.bincount(y,minlength=3)),rtol=1e-6)

    def test_existing_cache_preparation_accounting_and_immutability(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); cache=root/'legacy'; frame=synthetic_split(cache,records=('101',))
            frame.iloc[:-1].to_csv(cache/'input_manifest.csv',index=False)
            save_json(cache/'COMPLETE.json',dict(status='PASS',hashes={p.name:sha(p) for p in cache.iterdir() if p.is_file() and p.name!='COMPLETE.json'}))
            before={p.name:sha(p) for p in cache.iterdir() if p.is_file()}
            summary=prepare_split(frame,cache,root/'prepared','identity')
            self.assertEqual(summary['evaluation_beats'],18); self.assertEqual(summary['original_targets'],24)
            self.assertEqual(prepare_split(frame,cache,root/'prepared','identity'),summary)
            self.assertEqual(before,{p.name:sha(p) for p in cache.iterdir() if p.is_file()})

    def test_eval_cache_matches_uncached_no_labels_in_forward(self):
        with tempfile.TemporaryDirectory() as directory:
            synthetic_split(directory)
            with ReferenceDataset(directory) as data:
                model=NormalReferenceClassifier('M2',config()).eval()
                result,p,indices,_=predict(model,data,config(),torch.device('cpu'))
                batch=next(iter(data.loader(config()['evaluation_batch_size'])))
                with torch.no_grad(): direct=model(batch['current'],batch['reference'],batch['reference_map'],batch['rr']).softmax(-1).numpy()
                np.testing.assert_allclose(p[:len(direct)],direct,rtol=1e-5,atol=1e-7)
                data.labels=data.labels.copy(); data.labels[data.targets]=(data.labels[data.targets]+1)%3
                changed=predict(model,data,config(),torch.device('cpu'))[1]
                np.testing.assert_array_equal(p,changed)


class PipelineTests(unittest.TestCase):
    def test_default_command_selects_authorized_auto(self):
        from . import workflow
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(workflow,'auto_run',return_value=Path(directory)/'result') as driver:
                workflow.main(['--project',directory])
                driver.assert_called_once()
            with patch.object(workflow,'auto_run') as driver,patch.object(workflow,'inspect'):
                workflow.main(['--project',directory,'--inspect'])
                driver.assert_not_called()

    def test_authorized_auto_stages_and_failure_stop(self):
        import argparse
        from .workflow import auto_run
        c=config(); self.assertTrue(all(c['execution'].values()))
        with tempfile.TemporaryDirectory() as directory,redirect_stdout(io.StringIO()):
            project=Path(directory); workspace=project/'workspace'
            args=argparse.Namespace(run_dir=str(project/'auto'),new_run=False,config=None,phase1=None,raw=None,baseline=None,grid=None)
            commands=[]
            with patch('patient_attention_rr.workflow.main',side_effect=lambda a:commands.append(a)):
                root=auto_run(args,c,project,workspace)
            flags=['--prepare','--smoke','--pilot','--train','--evaluate','--report']
            self.assertEqual([next(f for f in flags if f in a) for a in commands],flags)
            self.assertIn('--approve-main-training',commands[3])
            self.assertEqual(read_json(root/'AUTO_RUN_STATE.json')['completed_test_models'],0)
            commands=[]; args.run_dir=str(project/'failed')
            def fail(a):
                commands.append(a)
                if '--pilot' in a: raise ValueError('diagnostic gate fixture')
            with patch('patient_attention_rr.workflow.main',side_effect=fail):
                with self.assertRaises(ValueError): auto_run(args,c,project,workspace)
            self.assertFalse(any('--train' in a for a in commands))
            self.assertEqual(read_json(Path(args.run_dir)/'AUTO_RUN_ERROR.json')['status'],'FAILED')

    def test_unrun_models_are_NA_not_zero(self):
        from .report import generate
        with tempfile.TemporaryDirectory() as directory,redirect_stdout(io.StringIO()):
            root=Path(directory); save_json(root/'config.json',config())
            table=generate(root)
            self.assertEqual(len(table),3); self.assertTrue(table.accuracy.isna().all())
            self.assertIn('N/A',(root/'reports'/'comparison_summary.html').read_text(encoding='utf-8'))

    def test_existing_GPU_job_is_blocked_before_memory_context(self):
        from types import SimpleNamespace
        from .core import resolve_device
        c=config(); c['device']='cuda'
        with patch('patient_attention_rr.core.torch.cuda.is_available',return_value=True), \
             patch('patient_attention_rr.core.subprocess.run',return_value=SimpleNamespace(returncode=0,stdout='987654321, 438',stderr='')), \
             patch('patient_attention_rr.core.torch.cuda.mem_get_info') as memory:
            with self.assertRaises(RuntimeError): resolve_device(c)
            memory.assert_not_called()

    def test_pilot_diagnostic_class_collapse(self):
        rows=[dict(validation_prediction_counts=dict(N=100,S=0,V=0),validation_S_f1=0)]*2
        self.assertEqual(pilot_diagnostics(rows)['status'],'REVIEW_REQUIRED')
        rows=[dict(validation_prediction_counts=dict(N=90,S=5,V=5),validation_S_f1=.1)]*2
        self.assertEqual(pilot_diagnostics(rows)['status'],'PASS')

    def test_pilot_main_resume_exact_test_and_reports(self):
        from . import engine
        from .report import generate,pilot_report
        c=config(); device=torch.device('cpu')
        with tempfile.TemporaryDirectory() as directory,redirect_stdout(io.StringIO()):
            root=Path(directory); save_json(root/'RUN.json',dict(identity='synthetic',synthetic=True)); save_json(root/'config.json',c)
            for split in ['train','validation','test']: synthetic_split(root/'inputs'/'B'/split,split,beats=16)
            train_until(root,'M2',c,device,'pilot')
            folder=root/'experiments'/'M2'
            self.assertFalse((folder/'TRAINING_COMPLETE.json').exists())
            with self.assertRaises(ValueError): evaluate(root,'M2',c,device,'test')
            original=engine.epoch_train
            with patch.object(engine,'epoch_train',side_effect=KeyboardInterrupt('synthetic interruption')):
                with self.assertRaises(KeyboardInterrupt): train_until(root,'M2',c,device,'main')
            train_until(root,'M2',c,device,'main')
            reference=root/'reference'; reference.mkdir(); shutil.copytree(root/'inputs',reference/'inputs'); save_json(reference/'RUN.json',read_json(root/'RUN.json'))
            train_until(reference,'M2',c,device,'main')
            a=load_checkpoint(folder,'last')['model']; b=load_checkpoint(reference/'experiments'/'M2','last')['model']
            for key in a: torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
            digest=sha(folder/'last_checkpoint.json'); train_until(root,'M2',c,device,'main'); self.assertEqual(digest,sha(folder/'last_checkpoint.json'))
            train_until(root,'M1',c,device,'pilot'); train_until(root,'M1',c,device,'main')
            train_until(root,'M0',c,device,'pilot'); train_until(root,'M0',c,device,'main')
            for name in ['M0','M1','M2']:
                evaluate(root,name,c,device,'validation'); evaluate(root,name,c,device,'test')
            review=pilot_report(root,c); self.assertEqual(review['status'],'PASS')
            table=generate(root); self.assertEqual(len(table),3)
            self.assertTrue((folder/'test'/'attention_analysis.csv').exists())
            self.assertTrue((folder/'test'/'confusion_matrix.png').exists())
            self.assertTrue((root/'reports'/'comparison_summary.html').exists())
            verify_evaluation(folder/'test')
            self.assertEqual(read_json(root/'reports'/'report_status.json')['completed_test_models'],3)


if __name__=='__main__': unittest.main()
