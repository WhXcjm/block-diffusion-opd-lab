"""Call the real score entry with minimal CPU dependencies and mismatched requests."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from opd.config import fingerprint
from opd.data import file_sha256
from opd.evaluation.identity import evaluation_identity


class ScoreIdentityTests(unittest.TestCase):
    def test_score_rejects_changed_weight_decoding_code_backend_and_prepared_seal(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);tokenizer=root/'tokenizer';tokenizer.mkdir();(tokenizer/'tokenizer.json').write_text('{}')
            protocol={k:k for k in ['harness_commit','harness_api_sha256','reference_protocol_sha256','adapter_sha256']}
            protocol.update(data={'revision':'fixed'},protocol={'task':'gsm8k'},scorer={'version':'fixed'})
            generation={'max_gen_toks':4096};task=SimpleNamespace(config=SimpleNamespace(generation_kwargs=generation))
            rows=[{'doc_id':0,'prompt_ids':[1],'generation':generation,'doc':{'gold':'2'}}]
            request={'task':'gsm8k','operation':'score','tokenizer_path':str(tokenizer),'doc_ids':[0],
                'weight_identity':{'sha256':'original'},'decoding':{'mode':'diffusion'},'code_identity':{'version':'original'},
                'backend_identity':{'version':'original'},'result_root':str(root/'unused'),
                'prepared_file':str(root/'prepared.json'),'response_file':str(root/'response.json')}
            identity=evaluation_identity(request,protocol,{'tokenizer.json':file_sha256(tokenizer/'tokenizer.json')},generation)
            prepared={'identity':identity,'identity_sha256':fingerprint(identity),'protocol':protocol,'requests':rows}
            spec=importlib.util.spec_from_file_location('score_service_under_test',Path(__file__).parents[1]/'scripts/harness_service.py')
            module=importlib.util.module_from_spec(spec)
            with patch.dict(sys.modules,{'transformers':SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a,**k:object()))}):
                spec.loader.exec_module(module)
            config={'project_root':str(root),'task_configs':{'gsm8k':{'doc_count':1319}}}
            for field in ['weight_identity','decoding','code_identity','backend_identity','prepared_seal']:
                bad=copy.deepcopy(request);saved=copy.deepcopy(prepared)
                if field=='prepared_seal':saved['identity_sha256']='different'
                elif field=='weight_identity':bad[field]={'sha256':'WRONG'}
                else:bad[field]={'version':'WRONG'}
                (root/'prepared.json').write_text(json.dumps(saved));(root/'request.json').write_text(json.dumps(bad))
                with self.subTest(field=field),patch.object(module,'load',return_value=config),\
                     patch.object(module,'benchmark_task',return_value=(task,rows,protocol)),\
                     patch.object(sys,'argv',['harness_service.py',str(root/'request.json')]),\
                     self.assertRaisesRegex(ValueError,'Score request identity'):
                    module.main()
            self.assertFalse((root/'response.json').exists());self.assertFalse((root/'unused').exists())


if __name__=='__main__':unittest.main()
