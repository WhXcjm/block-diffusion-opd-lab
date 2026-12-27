import copy
import importlib.util
import unittest
import tempfile
import json
import hashlib
from pathlib import Path

from opd.config import fingerprint
from opd.methods.common import Reconstruction
from opd.backends.mindspeed_mm.future import cache_pairs,future_geometry,suffix_scores,correct_targets
from opd.verification import VERIFIER_COMMIT,VERIFIER_SHA256,verification_request,validate_verification,read_verification_receipt


class FutureContractTests(unittest.TestCase):
    def test_host_job_rejects_stale_or_modified_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);response=root/'verifier-000000-response.json'
            response.write_text('{"results":[]}')
            job={'request_sha256':'input','response_file':response.name}
            receipt={'passed':True,'request_sha256':'input','response_sha256':hashlib.sha256(response.read_bytes()).hexdigest()}
            self.assertEqual(read_verification_receipt(root,job,receipt),{'results':[]})
            with self.assertRaises(ValueError):read_verification_receipt(root,job,dict(receipt,request_sha256='old'))
            with self.assertRaises(RuntimeError):read_verification_receipt(root,job,dict(receipt,passed=False,error='timeout'))
            response.write_text('{"results":[1]}')
            with self.assertRaises(ValueError):read_verification_receipt(root,job,receipt)

    def test_host_job_cannot_escape_request_directory(self):
        spec=importlib.util.spec_from_file_location('verifier_host',Path(__file__).parents[1]/'scripts/verifier_host.py')
        host=importlib.util.module_from_spec(spec);spec.loader.exec_module(host)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'logs').mkdir();request=root/'logs/verifier-000000-request.json';request.write_text('{}')
            job={'request_file':request.name,'request_sha256':host.digest(request),'response_file':'verifier-000000-response.json'}
            path=root/'logs/verifier-000000-job.json';path.write_text(json.dumps(job))
            self.assertEqual(host.checked_job(root,path)[0],job)
            path.write_text(json.dumps(dict(job,response_file='../escape.json')))
            with self.assertRaises(ValueError):host.checked_job(root,path)
            path.write_text(json.dumps(job));request.write_text('{"changed":true}')
            with self.assertRaises(ValueError):host.checked_job(root,path)

    def test_verified_gate_block_boundary_and_first_eos(self):
        reconstruction=Reconstruction((10,11,12,13,14,151645,16,17),
            (151669,151669,12,13,151669,151645,16,17),(0,1,4),(1,1))
        self.assertEqual(future_geometry(reconstruction,False),[])
        self.assertEqual(future_geometry(reconstruction,True),[(0,0,4),(1,1,4),(2,4,6)])
        masked=Reconstruction((10,11,12,13),(151669,151669,151669,151669),(0,1,2,3),(1,))
        self.assertEqual(future_geometry(masked,True),[])
        with self.assertRaises(ValueError):future_geometry(reconstruction,'false')

    def test_verifier_result_cannot_move_between_trajectories(self):
        source='source';record={'position':2,'source_id':7,'prompt_ids':[1,2],
            'student_rollout':{'raw_tokens':[4,5],'weight_version':'student'}}
        identity={'verifier_commit':VERIFIER_COMMIT,'verifier_sha256':VERIFIER_SHA256,
            'math_verify_version':'0.9.0','source_data_sha256':source,'tokenizer_files':{'tokenizer.json':'digest'}}
        body={'identity':identity,'request':verification_request(record,source),
            'result':{'correct':True,'applicable':True,'reason':'correct'}}
        record['verification']=dict(body,record_sha256=fingerprint(body));expected=fingerprint(identity)
        self.assertTrue(validate_verification(record,expected_identity_sha256=expected,source_data_sha256=source)['correct'])
        for key,value in [('source_id',8),('position',3),('prompt_ids',[9])]:
            changed=copy.deepcopy(record);changed[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                validate_verification(changed,expected_identity_sha256=expected,source_data_sha256=source)
        changed=copy.deepcopy(record);changed['student_rollout']['raw_tokens']=[8,9]
        with self.assertRaises(ValueError):validate_verification(changed,expected_identity_sha256=expected,source_data_sha256=source)


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('transformers'),
                     'Causal cache oracle requires the pinned Torch/Transformers environment')
class FutureCacheOracleTests(unittest.TestCase):
    def setUp(self):
        import torch
        from transformers import Qwen3Config,Qwen3ForCausalLM
        torch.set_num_threads(1);torch.manual_seed(404)
        config=Qwen3Config(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=2,
            num_attention_heads=2,num_key_value_heads=2,head_dim=8,max_position_embeddings=64,
            attention_dropout=0.0)
        config._attn_implementation='eager'
        self.model=Qwen3ForCausalLM(config).eval().requires_grad_(False)
        self.clean=torch.tensor([1,2,3,4,5,6,7])

    def uncached(self,position,end,candidates):
        import torch
        values=[]
        with torch.no_grad():
            for token in candidates:
                inputs=self.clean[:end].clone();inputs[position]=token
                logits=self.model(input_ids=inputs[None],use_cache=False).logits[0,position:end-1].float()
                values.append(logits.log_softmax(-1).gather(-1,self.clean[position+1:end,None]).sum())
        return torch.stack(values)

    def test_cloned_prefix_scores_match_full_causal_forward_and_leave_cache_unchanged(self):
        import torch
        with torch.no_grad():cache=self.model.model(input_ids=self.clean[None],use_cache=True).past_key_values
        before=[tuple(t.clone() for t in layer) for layer in cache_pairs(cache)]
        candidates=[4,9,13];position=3;end=7
        per_branch=sum(t[:,:,:position].numel()*t.element_size() for layer in before for t in layer)
        actual=suffix_scores(self.model,cache,self.clean,position=position,future_end=end,
            candidates=candidates,max_cache_bytes=2*per_branch)
        torch.testing.assert_close(actual,self.uncached(position,end,candidates),atol=1e-5,rtol=1e-6)
        for original,current in zip(before,cache_pairs(cache)):
            for a,b in zip(original,current):self.assertTrue(torch.equal(a,b))

    def test_correction_uses_candidate_union_and_separate_reference(self):
        import torch
        reconstruction=Reconstruction((4,5,6,7),(151669,5,6,7),(0,),(1,))
        with torch.no_grad():teacher=self.model(input_ids=self.clean[None],use_cache=False).logits[0,[2]]
        student=torch.randn_like(teacher)
        uncorrected,audit=correct_targets(self.model,None,self.clean,3,reconstruction,teacher,student,
                                          verified=False,cache_budget=4096)
        self.assertIs(uncorrected,teacher);self.assertEqual(audit['eligible_positions'],0)
        corrected,audit=correct_targets(self.model,None,self.clean,3,reconstruction,teacher,student,
                                        verified=True,cache_budget=4096)
        row=audit['rows'][0];ids=torch.tensor(row['candidate_ids'])
        expected_ids=torch.cat((teacher[0].topk(16).indices,student[0].topk(16).indices)).unique()
        self.assertTrue(torch.equal(ids,expected_ids));self.assertEqual(row['reference_token'],4)
        score=self.uncached(3,7,[*ids.tolist(),4]);expected=teacher[0].float().log_softmax(-1)
        expected[ids]+=0.5*(score[:-1]-score[-1]);expected=expected.log_softmax(-1)
        torch.testing.assert_close(corrected[0],expected,atol=1e-5,rtol=1e-6)


if __name__=='__main__':unittest.main()
