"""Run the pinned OPDLM verifier in the isolated CPU scoring environment."""
import importlib.util
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys

from transformers import AutoTokenizer
from opd.config import fingerprint
from opd.data import file_sha256
from opd.checkpoint import atomic_text
from opd.verification import VERIFIER_COMMIT,VERIFIER_SHA256


def main():
    parser=argparse.ArgumentParser();parser.add_argument('request');parser.add_argument('--response-file')
    args=parser.parse_args();request=json.loads(Path(args.request).read_text());root=Path(request['project_root'])
    repo=root/'code/MindSpeed-LLM-AR-Diffusion';source=repo/'mindspeed_llm/experimental/dopd/opdlm_verifier.py'
    commit=subprocess.check_output(['git','-c','safe.directory='+str(repo),'-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    if commit!=VERIFIER_COMMIT or file_sha256(source)!=VERIFIER_SHA256 or version('math-verify')!='0.9.0':
        raise RuntimeError('Pinned training verifier identity changed')
    spec=importlib.util.spec_from_file_location('pinned_opdlm_verifier',source)
    verifier=importlib.util.module_from_spec(spec);spec.loader.exec_module(verifier);verifier.validate_runtime()
    tokenizer_path=Path(request['tokenizer_path'])
    files={p.name:file_sha256(p) for p in tokenizer_path.iterdir() if p.is_file()
        and ('token' in p.name or p.name in ['vocab.json','merges.txt','chat_template.jinja'])}
    if files!=request['tokenizer_files']:raise ValueError('Verifier tokenizer differs from rollout tokenizer')
    tokenizer=AutoTokenizer.from_pretrained(tokenizer_path,local_files_only=True)
    # Benign fixtures test the same environment before any generated code runs.
    selftest={
        'math':verifier._verify_math_detailed(r'\boxed{2}',{'ground_truth_answer':'2'}),
        'science':verifier._verify_science_detailed('The answer is A.',{'ground_truth_answer':'A'}),
        'code_function':verifier._verify_code_detailed('```python\ndef add(a,b): return a+b\n```',
            {'fn_name':'add','tests_json':{'type':'fn_call','fn_name':'add','cases':[{'args':[1,2],'expected':3}]}}),
        'code_stdio':verifier._verify_code_detailed('```python\nprint(input())\n```',
            {'tests_json':{'type':'stdio','cases':[{'input':'hello\n','output':'hello'}]}})}
    if not all(row['correct'] for row in selftest.values()):raise RuntimeError('Verifier environment self-test failed: '+repr(selftest))
    identity={'verifier_commit':commit,'verifier_sha256':VERIFIER_SHA256,'math_verify_version':version('math-verify'),
        'source_data_sha256':request['source_data_sha256'],'tokenizer_files':files}
    results=[]
    for item in request['items']:
        result=verifier.verify_opdlm_record_detailed(response_ids=item['response_ids'],tokenizer=tokenizer,record=item['source_record'])
        if result['reason']=='code_verification_error':raise RuntimeError('Code verifier could not execute: '+repr(result))
        body={'identity':identity,'request':item['request'],'source_record_sha256':fingerprint(item['source_record']),'result':result}
        results.append(dict(body,record_sha256=fingerprint(body)))
    output={'identity':identity,'identity_sha256':fingerprint(identity),'selftest':selftest,'results':results}
    atomic_text(Path(args.response_file or request['response_file']),json.dumps(output,ensure_ascii=False,allow_nan=False)+'\n')


if __name__=='__main__':main()
