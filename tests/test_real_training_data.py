import copy
from pathlib import Path
import unittest

from opd.config import load,fingerprint
from opd.methods.common import sample_seed
from opd.methods.sft import reconstruct
from opd.training_data import select_update,sft_sample,opd_sample,teacher_predictor_offsets


class RealTrainingDataTests(unittest.TestCase):
    def setUp(self):
        self.config=load(Path(__file__).resolve().parents[1]/'configs/experiment.yaml')
        self.version='f'*64
        prompt=[151644,4,8];tokens=[1,2,3,4,151645,5]
        self.record={'position':0,'round':1,'sample_index':0,'source_id':23,'prompt_ids':prompt,
            'prompt_ids_sha256':fingerprint(prompt),'teacher_token_ids':tokens,'teacher_weight_version':self.version,
            'teacher_request':{'prompt_ids':prompt,'token_ids':tokens,'weight_version':self.version,
                'actual_request':dict(self.config['method_configs']['sft']['label_generation'],n=1,stop=None,do_sample=True)}}

    def test_real_teacher_reconstruction_keeps_frozen_seed_and_excludes_eos(self):
        sample=sft_sample(self.record,self.config,self.version)
        expected=reconstruct([1,2,3,4],max_tokens=100,seed=sample_seed(1,0,1))
        self.assertEqual(sample['reconstruction'],expected)
        self.assertGreater(len(expected.supervised),0)

    def test_wrong_teacher_input_protocol_or_output_is_rejected(self):
        for key,value in [('prompt_ids',[1,4]),('weight_version','b'*64),('token_ids',[6]),
                          ('actual_request',{'max_tokens':100})]:
            record=copy.deepcopy(self.record);record['teacher_request'][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):sft_sample(record,self.config,self.version)

    def test_data_parallel_partition_covers_each_update_once(self):
        rows=[{'position':p} for p in range(8,16)]
        partitions=[select_update(rows,completed_updates=1,effective_batch=8,data_rank=d,data_parallel=8) for d in range(8)]
        self.assertEqual([r['position'] for part in partitions for r in part],list(range(8,16)))
        for bad in [rows[::-1],rows[:-1],rows[:7]+[rows[0]]]:
            with self.assertRaises(ValueError):select_update(bad,completed_updates=1,effective_batch=8,data_rank=0,data_parallel=8)

    def rollout_record(self):
        record=copy.deepcopy(self.record);seed=sample_seed(1,0,0)
        record['student_rollout']={'position':0,'source_id':23,'prompt_ids':record['prompt_ids'],
            'weight_version':'student_version','seed':seed,'raw_tokens':[11,12,151645,99],
            'token_ids':[11,12,151645],'first_reveal':[1,2,3,4],
            'actual_request':{'max_tokens':100,'temperature':1.0,'top_p':1.0,'top_k':-1,'n':1,
                              'seed':seed,'do_sample':True,'ignore_eos':False,'stop':[]}}
        return record

    def test_real_rollout_retains_last_block_and_excludes_eos_from_supervision(self):
        for method in ['opdlm-top16','eopdlm','visopd']:
            sample=opd_sample(self.rollout_record(),self.config,method=method,
                              rollout_version='student_version',teacher_version=self.version)
            self.assertEqual(sample['reconstruction'].response,(11,12,151645,99))
            self.assertTrue(all(p<2 for p in sample['reconstruction'].supervised))
            self.assertEqual(sample['teacher_weight_version'],self.version)
            self.assertEqual(sample['method'], method)
            self.assertEqual(sample['loss_seed'], sample_seed(1, 0, 2))
            self.assertNotIn('verification', sample)

    def test_rollout_rejects_wrong_weights_seed_prompt_or_reveal_positions(self):
        for key,value in [('weight_version','wrong'),('seed',42),('prompt_ids',[2]),
                          ('first_reveal',[0,1,2,3]),('token_ids',[11,12]),('raw_tokens',[151669])]:
            record=self.rollout_record();record['student_rollout'][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                opd_sample(record,self.config,method='opdlm-top16',rollout_version='student_version',teacher_version=self.version)

    def test_teacher_predicts_response_from_previous_clean_position(self):
        self.assertEqual(teacher_predictor_offsets(5,8,[0,3,7]),[4,7,11])
        for arguments in [(0,8,[0]),(5,8,[8]),(5,8,[3,0]),(5,8,[0,0])]:
            with self.assertRaises(ValueError):teacher_predictor_offsets(*arguments)

    def test_current_rollout_audit_metadata_does_not_change_supervision(self):
        from unittest.mock import patch
        for method in ['opdlm-top16','dopd-top16','eopdlm','visopd']:
            record=self.rollout_record()
            with patch('opd.verification.validate_verification',return_value={'correct':False}):
                before=opd_sample(record,self.config,method=method,rollout_version='student_version',teacher_version=self.version)
                record['student_rollout']['actual_request'].update(
                    remasking_strategy='low_confidence_dynamic',dynamic_threshold=0.9,
                    decoding_mode='dynamic_sampling',block_size=4,denoising_steps_per_block=4,
                    mask_token_id=151669,eos_token_id=151645,diagnostic_note='extra audit field')
                after=opd_sample(record,self.config,method=method,rollout_version='student_version',teacher_version=self.version)
                self.assertEqual(before,after)
                # Already saved v2 training audits had a descriptive greedy label,
                # while their actual temperature/do_sample were stochastic.
                record['student_rollout']['actual_request']['decoding_mode']='dynamic_greedy'
                self.assertEqual(before,opd_sample(record,self.config,method=method,
                    rollout_version='student_version',teacher_version=self.version))

    def test_changed_computation_parameters_still_identify_the_problem(self):
        for key,value in [('max_tokens',99),('temperature',0.0),('top_p',0.8),('top_k',1),
                          ('n',2),('seed',42),('do_sample',False),('ignore_eos',True),('stop',['x']),
                          ('remasking_strategy','low_confidence_static'),('dynamic_threshold',0.8),
                          ('block_size',8),('denoising_steps_per_block',2),('mask_token_id',0),('eos_token_id',0)]:
            record=self.rollout_record();record['student_rollout']['actual_request'][key]=value
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,key):
                opd_sample(record,self.config,method='opdlm-top16',rollout_version='student_version',teacher_version=self.version)


if __name__=='__main__':unittest.main()
