"""Phased tests. Synthetic unless a test explicitly says downloaded real cache."""
import copy
import io
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from .model import AdaptiveECG,MODELS,UNKNOWN
from .data import session_plan,SplitData,causal_crop,contiguous_ids,validate_config,audit_split_frames,prepare_split
from .core import read_json,save_json,sha,seed_all
from .engine import stream,fixed_feedback,register_first_prediction,train,load_checkpoint,evaluate,probe_storage
from .testing import synthetic_split


def configuration():
    config=read_json(Path(__file__).parent/'config.json')
    config.update(window_size=5,cpu_threads=1,dropout=0.,tbptt_steps=4,max_epochs=2,device='cpu')
    return config


class Phase2Sessions(unittest.TestCase):
    def test_short_window15_session_is_explicitly_excluded(self):
        config=configuration(); config['window_size']=15
        with tempfile.TemporaryDirectory() as directory:
            meta=synthetic_split(directory,config,beats=14)
            self.assertFalse(meta.evaluation_eligible.any())
            self.assertEqual(set(meta.exclusion_reason),{'no_post_initialization_full_window'})

    def test_existing_cache_session_preparation_and_accounting(self):
        c=configuration()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); cache=root/'cache'; output=root/'prepared'
            frame=synthetic_split(cache,c,beats=24)
            # Legacy preprocessing omits the last original beat; keep the full split denominator.
            frame.iloc[:-1].to_csv(cache/'input_manifest.csv',index=False)
            save_json(cache/'COMPLETE.json',dict(status='PASS',signature='synthetic-legacy',
                hashes={p.name:sha(p) for p in cache.iterdir() if p.is_file() and p.name!='COMPLETE.json'}))
            summary=prepare_split(frame,None,cache,output,c)
            self.assertEqual(summary['original_targets'],24)
            self.assertEqual(summary['evaluation_beats'],18)
            self.assertEqual(sum(summary['excluded_reasons'].values()),6)
            self.assertTrue((output/'patient_coverage.csv').exists())
            with SplitData(output) as data:
                self.assertEqual(data.meta.iloc[0].rr_previous_seconds,0.)
                self.assertEqual(data.meta.iloc[0].rr_reference_beat_id,'')
                self.assertEqual(data.wave([5]).shape,(1,280))
            self.assertEqual(prepare_split(frame,None,cache,output,c),summary)

    def test_DS1_DS2_201202_and_patient_leakage(self):
        from .legacy.utils import DS1,DS2
        def frame(records,split,lo=0):
            return pd.DataFrame([dict(record_id=r,patient_group_id='shared201' if r in ['201','202'] else 'p'+r,
                beat_id=r+':'+split,split=split,interval_start_sample=lo,interval_end_sample_exclusive=lo+100) for r in records])
        candidates=sorted(DS1-{'201'})
        frames={'A':{s:frame(['100'],s,lo) for s,lo in [('train',0),('validation',100),('test',200)]},
                'B':{'train':frame(candidates[:-4],'train'),'validation':frame(candidates[-4:],'validation'),'test':frame(sorted(DS2),'test')}}
        common=frame(['201','202'],'test')
        self.assertEqual(audit_split_frames(frames,common)['status'],'PASS')
        bad=copy.deepcopy(frames)
        bad['B']['test'].loc[0,'patient_group_id']=bad['B']['train'].patient_group_id.iloc[0]
        with self.assertRaises(ValueError): audit_split_frames(bad,common)
        bad=copy.deepcopy(frames)
        bad['B']['train']=pd.concat([bad['B']['train'],frame(['201'],'train')],ignore_index=True)
        with self.assertRaises(ValueError): audit_split_frames(bad,common)
        common.loc[0,'patient_group_id']='wrong'
        with self.assertRaises(ValueError): audit_split_frames(frames,common)

    def test_oracle_delay_and_barriers(self):
        config=configuration()
        with tempfile.TemporaryDirectory() as directory:
            meta=synthetic_split(Path(directory)/'first',config,beats=24)
            # A removed original beat/non-beat event is a hard break despite adjacent rows.
            meta.loc[12:,'original_annotation_order']+=1
            meta.loc[12:,'original_beat_order']+=1
            _,sessions=session_plan(meta,config)
            self.assertEqual(len(sessions),2)
            self.assertTrue(sessions[0]['initialized'])
            self.assertFalse(sessions[1]['initialized'])
            self.assertEqual(sessions[0]['init_indices'],list(range(5)))
            config.update(normal_init_beats=3,window_size=7)
            m,s=session_plan(meta.iloc[:12],config)
            self.assertEqual(s[0]['prediction_indices'][0],6)
            self.assertEqual(m.loc[3,'exclusion_reason'],'window_warmup')
            self.assertEqual(m.loc[0,'rr_previous_seconds'],0.)

    def test_patient_record_split_boundaries(self):
        c=configuration()
        with tempfile.TemporaryDirectory() as directory:
            m=synthetic_split(directory,c,records=('100','101'),beats=12)
            self.assertEqual(len(set(contiguous_ids(m))),2)
            m.loc[6:11,'split']='test'
            self.assertEqual(len(set(contiguous_ids(m))),3)
            m.loc[3:5,'patient_group_id']='different'
            self.assertEqual(len(set(contiguous_ids(m))),4)

    def test_future_signal_cannot_change_causal_crop(self):
        x=np.linspace(-1,1,1000)
        before=causal_crop(x,600,0,0,1000)
        x[601:]=100000
        np.testing.assert_array_equal(before,causal_crop(x,600,0,0,1000))
        self.assertIsNone(causal_crop(x,100,0,0,1000))
        self.assertIsNone(causal_crop(x,600,500,0,1000))


class Phase3to6Models(unittest.TestCase):
    def test_v2_defaults_window15_and_authorized_stages(self):
        config=read_json(Path(__file__).parent/'config.json')
        self.assertEqual(config['window_size'],15)
        self.assertEqual(config['class_weights'],'inverse_frequency')
        self.assertTrue(all(config['execution'].values()))
        for name in MODELS:
            model=AdaptiveECG(name,config)
            trace={}
            output,_=model(torch.randn(1,15,280),torch.ones(1,15,1),torch.randn(1,5,280),
                           torch.ones(1,1),torch.full((1,15),UNKNOWN,dtype=torch.long),trace=trace)
            self.assertEqual(tuple(output.shape),(1,3))
            output.square().mean().backward()
            self.assertEqual(trace['token_count'],15+(2 if name.endswith('-D') else 1 if name.endswith('-T') else 0))

    def setUp(self):
        self.c=configuration(); seed_all(42,1)
        self.wave=torch.randn(2,5,280); self.initial=torch.randn(2,5,280)
        self.rr=torch.ones(2,5,1); self.normal_rr=torch.ones(2,1)
        self.feedback=torch.full((2,5),UNKNOWN,dtype=torch.long)

    def test_all10_shapes_backprop_and_once(self):
        for name in MODELS:
            with self.subTest(name=name):
                model=AdaptiveECG(name,self.c); trace={}
                if model.use_gru:
                    calls=[]; handle=model.gru.register_forward_hook(lambda *args:calls.append(1))
                logits,state=model(self.wave,self.rr,self.initial,self.normal_rr,self.feedback,trace=trace)
                self.assertEqual(tuple(logits.shape),(2,3)); self.assertTrue(torch.isfinite(logits).all())
                logits.square().mean().backward()
                self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
                self.assertGreater(float(model.cnn.convolutions[0].weight.grad.abs().sum()),0.)
                self.assertEqual(trace['token_count'],5+(2 if name.endswith('-D') else 1 if name.endswith('-T') else 0))
                if model.use_gru:
                    self.assertEqual(len(calls),1); handle.remove()
                    torch.testing.assert_close(trace['delta'],trace['current_state']-trace['previous_state'])
                if name.endswith('-D'):
                    self.assertGreater(float(model.gru.weight_ih.grad.abs().sum()),0.)

    def test_temporal_gradient_and_detach(self):
        model=AdaptiveECG('W5-T',self.c)
        proto=model.prototype(self.initial)
        embeddings=model.cnn(self.wave.reshape(-1,280)).reshape(2,5,128)
        _,s1=model.forward_features(embeddings,self.rr,proto,self.normal_rr,self.feedback)
        s1.retain_grad()
        logits,s2=model.forward_features(embeddings,self.rr,proto,self.normal_rr,self.feedback,s1)
        logits.square().mean().backward()
        self.assertIsNotNone(s1.grad); self.assertGreater(float(s1.grad.abs().sum()),0.)
        self.assertGreater(float(model.gru.weight_hh.grad.abs().sum()),0.)
        detached=s2.detach()
        self.assertIsNone(detached.grad_fn)
        torch.testing.assert_close(detached,s2)

    def test_last_token_and_state_patient_independence(self):
        model=AdaptiveECG('W5-D',self.c).eval(); observed=[]
        handle=model.transformer.register_forward_hook(lambda module,inputs,output:observed.append(output))
        trace={}
        a,_=model(self.wave,self.rr,self.initial,self.normal_rr,self.feedback,trace=trace)
        torch.testing.assert_close(trace['last_beat'],observed[-1][:,-1])
        # Independent session starts do not retain state on the module.
        model(self.wave*2,self.rr,self.initial*3,self.normal_rr,self.feedback)
        b,_=model(self.wave,self.rr,self.initial,self.normal_rr,self.feedback)
        torch.testing.assert_close(a,b); handle.remove()

    def test_feedback_immutable_and_current_unknown(self):
        store={0:0}; register_first_prediction(store,1,2)
        self.assertEqual(fixed_feedback([0,1,2],store,'cpu').tolist(),[[0,2,UNKNOWN]])
        with self.assertRaises(ValueError): register_first_prediction(store,1,1)
        model=AdaptiveECG('W6-D',self.c)
        bad=self.feedback.clone(); bad[:,-1]=0
        with self.assertRaises(ValueError): model(self.wave,self.rr,self.initial,self.normal_rr,bad)
        with self.assertRaises(ValueError): model(self.wave,self.rr,self.initial,torch.zeros_like(self.normal_rr),self.feedback)


class Phase7to10Pipeline(unittest.TestCase):
    def test_train_only_class_weight_formula(self):
        from .engine import class_weights
        config=configuration()
        with tempfile.TemporaryDirectory() as directory:
            synthetic_split(directory,config,beats=24)
            with SplitData(directory) as data:
                y=data.labels[data.meta.evaluation_eligible.to_numpy()]
                weights=class_weights(data,'inverse_frequency',torch.device('cpu'))
                np.testing.assert_allclose(weights.numpy(),len(y)/(3*np.bincount(y,minlength=3)),rtol=1e-6)

    def test_autorun_stage_order_and_failure_gate(self):
        import argparse
        from .workflow import auto_run
        config=read_json(Path(__file__).parent/'config.json')
        with tempfile.TemporaryDirectory() as directory,redirect_stdout(io.StringIO()):
            project=Path(directory).resolve(); workspace=project/'workspace'
            args=argparse.Namespace(run_dir=str(project/'auto'),new_run=False,config=None,baseline=None,
                phase1=None,raw=None,input_policy=None,approve_training=False,models=list(MODELS),datasets=['A','B'])
            captured=[]
            def fake_main(arguments): captured.append(arguments)
            with patch('patient_adaptive_v2.workflow.main',side_effect=fake_main):
                root=auto_run(args,config,project,workspace)
            self.assertEqual([next(flag for flag in ['--prepare','--smoke','--train','--evaluate','--report'] if flag in command) for command in captured],
                             ['--prepare','--smoke','--train','--evaluate','--report'])
            self.assertIn('--approve-training',captured[2])
            self.assertEqual(read_json(root/'AUTO_RUN_STATE.json')['completed_test_experiments'],0)
            args.run_dir=str(project/'fail'); captured=[]
            def fail_smoke(arguments):
                captured.append(arguments)
                if '--smoke' in arguments: raise RuntimeError('smoke gate fixture failure')
            with patch('patient_adaptive_v2.workflow.main',side_effect=fail_smoke):
                with self.assertRaises(RuntimeError): auto_run(args,config,project,workspace)
            self.assertFalse(any('--train' in command for command in captured))
            self.assertEqual(read_json(Path(args.run_dir)/'AUTO_RUN_ERROR.json')['status'],'FAILED')

    def test_tbptt_multiple_optimizer_steps_all_models(self):
        c=configuration()
        with tempfile.TemporaryDirectory() as directory,redirect_stdout(io.StringIO()):
            synthetic_split(directory,c,beats=14)
            with SplitData(directory) as data:
                for name in MODELS:
                    network=AdaptiveECG(name,c); optimizer=torch.optim.AdamW(network.parameters(),lr=.0003)
                    result,prob,indices,chunks=stream(network,data,c,torch.device('cpu'),optimizer)
                    self.assertEqual(len(indices),9); self.assertEqual(len(chunks),3)
                    self.assertTrue(np.isfinite(prob).all())
                    if network.use_gru: self.assertGreater(sum(x['gru_gradient_norm'] for x in chunks),0.)

    def test_no_teacher_forcing_or_validation_optimizer(self):
        c=configuration()
        with tempfile.TemporaryDirectory() as directory:
            synthetic_split(directory,c,beats=14)
            with SplitData(directory) as data:
                model=AdaptiveECG('W6-D',c); before={k:v.clone() for k,v in model.state_dict().items()}
                a=stream(model,data,c,torch.device('cpu'))
                # Modify truth after the fixed oracle warm-up; predictions must not change.
                data.labels=data.labels.copy()
                data.labels[5:]=(data.labels[5:]+1)%3
                b=stream(model,data,c,torch.device('cpu'))
                np.testing.assert_array_equal(a[1],b[1])
                for k,v in model.state_dict().items(): torch.testing.assert_close(v,before[k])

    def test_checkpoint_resume_evaluation_and_report(self):
        from . import engine
        from .report import generate
        c=configuration(); spec='W5-D'; device=torch.device('cpu')
        with tempfile.TemporaryDirectory() as directory,redirect_stdout(io.StringIO()):
            root=Path(directory); save_json(root/'config.json',c); save_json(root/'RUN.json',dict(identity='synthetic-only',synthetic=True))
            for split in ['train','validation','test']: synthetic_split(root/'inputs'/'A'/split,c,split,beats=14)
            original=engine.stream; calls=[0]
            def interrupt(*args,**kwargs):
                calls[0]+=1
                if calls[0]==3: raise KeyboardInterrupt('synthetic interrupt before epoch2')
                return original(*args,**kwargs)
            with patch.object(engine,'stream',side_effect=interrupt):
                with self.assertRaises(KeyboardInterrupt): train(root,spec,'A',c,device)
            self.assertEqual(load_checkpoint(root/'experiments'/f'{spec}_A','last')['epoch'],1)
            done=train(root,spec,'A',c,device); self.assertEqual(done['epochs'],2)
            folder=root/'experiments'/f'{spec}_A'
            # Interrupted/resumed and uninterrupted runs must end with identical parameters.
            reference=root/'reference'; reference.mkdir()
            import shutil
            shutil.copytree(root/'inputs',reference/'inputs')
            save_json(reference/'RUN.json',read_json(root/'RUN.json'))
            train(reference,spec,'A',c,device)
            left=load_checkpoint(folder,'last')['model']
            right=load_checkpoint(reference/'experiments'/f'{spec}_A','last')['model']
            for key in left: torch.testing.assert_close(left[key],right[key],rtol=0,atol=0)
            best_sha=sha(folder/'best_checkpoint.json')
            train(root,spec,'A',c,device); self.assertEqual(best_sha,sha(folder/'best_checkpoint.json'))
            evaluation=evaluate(root,spec,'A',c,device)
            self.assertEqual(evaluation['total'],9)
            table=generate(root)
            self.assertEqual(len(table),20)
            self.assertTrue((root/'reports'/'experiment_report.html').is_file())
            self.assertIn('N/A',(root/'reports'/'experiment_report.html').read_text(encoding='utf-8'))
            self.assertTrue((root/'figures'/'confusion_matrices'/f'{spec}_A.png').exists())
            self.assertTrue((root/'metrics'/'common_beat_metrics.csv').exists())
            self.assertFalse((folder/'checkpoints').exists())


if __name__=='__main__':
    unittest.main()
