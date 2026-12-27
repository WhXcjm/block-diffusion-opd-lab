"""Training verifier provenance, independent of model/runtime imports."""
from opd.config import fingerprint
from pathlib import Path
import hashlib
import json
import time
from opd.checkpoint import atomic_text

VERIFIER_COMMIT='5a08db4cb6af8899c07fb5f494c129aa361cc02f'
VERIFIER_SHA256='ef8ddec8d3fec3dd029e82dfe8a655213884356d262502ed12425775023aa536'


def request_isolated_verification(request_path, *, timeout):
    """The sole host scheduler owns the CPU sibling container, never Ray workers."""
    request_path=Path(request_path);tag=request_path.name.removesuffix('-request.json')
    job={'request_file':request_path.name,'request_sha256':hashlib.sha256(request_path.read_bytes()).hexdigest(),
         'response_file':tag+'-response.json'}
    atomic_text(request_path.with_name(tag+'-job.json'),json.dumps(job)+'\n')
    receipt=request_path.with_name(tag+'-job-result.json');deadline=time.monotonic()+timeout
    while not receipt.exists():
        if time.monotonic()>deadline:raise TimeoutError('Isolated CPU verifier did not finish')
        time.sleep(0.25)
    return read_verification_receipt(request_path.parent,job,json.loads(receipt.read_text()))


def read_verification_receipt(directory,job,receipt):
    if receipt.get('request_sha256')!=job['request_sha256']:raise ValueError('Stale verifier job receipt')
    if not receipt.get('passed'):raise RuntimeError('Isolated verifier failed: '+str(receipt.get('error')))
    response=Path(directory)/job['response_file']
    if hashlib.sha256(response.read_bytes()).hexdigest()!=receipt['response_sha256']:
        raise ValueError('Verifier response changed after publication')
    return json.loads(response.read_text())


def verification_request(record,source_data_sha256):
    rollout=record['student_rollout']
    return {'position':record['position'],'source_id':record['source_id'],
        'prompt_ids_sha256':fingerprint(record['prompt_ids']),'response_ids_sha256':fingerprint(rollout['raw_tokens']),
        'rollout_weight_version':rollout['weight_version'],'source_data_sha256':source_data_sha256}


def validate_verification(record,*,expected_identity_sha256,source_data_sha256):
    value=record['verification'];body={k:v for k,v in value.items() if k!='record_sha256'}
    if (fingerprint(body)!=value['record_sha256'] or fingerprint(value['identity'])!=expected_identity_sha256
            or value['request']!=verification_request(record,source_data_sha256)):
        raise ValueError('Verifier output does not match the actual trajectory and source data')
    identity=value['identity']
    if (identity['verifier_commit']!=VERIFIER_COMMIT or identity['verifier_sha256']!=VERIFIER_SHA256
            or identity['source_data_sha256']!=source_data_sha256 or identity['math_verify_version']!='0.9.0'):
        raise ValueError('Training verifier protocol changed')
    result=value['result']
    if not isinstance(result.get('correct'),bool) or not isinstance(result.get('applicable'),bool) or not result.get('reason'):
        raise ValueError('Incomplete training verifier result')
    return result
