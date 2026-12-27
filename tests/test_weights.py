import json
from pathlib import Path
import struct
import tempfile
import unittest

from opd.weights import INDEX, weight_identity
from weight_fixture import write_model


class WeightIdentityTests(unittest.TestCase):
    def test_every_fused_source_is_required_before_loading(self):
        names=['self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','mlp.gate_proj','mlp.up_proj']
        for name in names:
            with self.subTest(name=name),tempfile.TemporaryDirectory() as directory:
                path=Path(directory);write_model(path,missing='model.layers.0.'+name+'.weight')
                # The index consistently omits the tensor too: this must fail
                # architecture coverage, not just an index mismatch.
                with self.assertRaisesRegex(ValueError,'coverage mismatch'):weight_identity(path)

    def test_shapes_and_unquantized_storage_are_enforced(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory);write_model(path,shape_change='model.layers.0.self_attn.q_proj.weight')
            with self.assertRaisesRegex(ValueError,'shape mismatch'):weight_identity(path)
            write_model(path);shard=next(path.glob('*.safetensors'))
            shard.write_bytes(shard.read_bytes().replace(b'"F32"',b'"I32"'))
            with self.assertRaisesRegex(ValueError,'FP32/BF16'):weight_identity(path)

    def test_index_content_and_actual_mapping_both_affect_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory);write_model(path);before=weight_identity(path)
            index=json.loads((path/INDEX).read_text());index['metadata']['note']='index-only change'
            (path/INDEX).write_text(json.dumps(index));after=weight_identity(path)
            self.assertNotEqual(before['sha256'],after['sha256'])
            self.assertEqual(before['load_manifest'],after['load_manifest'])
            key=next(iter(index['weight_map']));index['weight_map'][key]='../outside.safetensors'
            (path/INDEX).write_text(json.dumps(index))
            with self.assertRaisesRegex(ValueError,'mapping'):weight_identity(path)

    def test_missing_index_wrong_total_or_unlisted_shard_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory);write_model(path);index=json.loads((path/INDEX).read_text())
            index['metadata']['total_size']+=4;(path/INDEX).write_text(json.dumps(index))
            with self.assertRaisesRegex(ValueError,'total_size'):weight_identity(path)
            (path/INDEX).unlink()
            with self.assertRaisesRegex(ValueError,'require a verified'):weight_identity(path)
            write_model(path);first=next(path.glob('*.safetensors'))
            (path/'extra.safetensors').write_bytes(first.read_bytes())
            with self.assertRaisesRegex(ValueError,'Duplicate source'):weight_identity(path)

    def test_tied_head_may_be_omitted_or_identical_but_not_conflicting(self):
        for tied,head,value,valid in [(True,False,1.,True),(True,True,1.,True),
                                     (True,True,2.,False),(False,False,1.,False),(False,True,2.,True)]:
            with self.subTest(tied=tied,head=head,value=value),tempfile.TemporaryDirectory() as directory:
                path=Path(directory);write_model(path,tied=tied,head=head,head_value=value)
                if valid:
                    identity=weight_identity(path)
                    self.assertEqual(identity['load_manifest']['tensor_count'],13+head)
                else:
                    with self.assertRaises(ValueError):weight_identity(path)

    def test_truncation_duplicate_json_and_payload_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory);write_model(path,shards=1);before=weight_identity(path)
            shard=path/'model.safetensors';raw=shard.read_bytes();shard.write_bytes(raw[:-1])
            with self.assertRaisesRegex(ValueError,'Truncated'):weight_identity(path)
            shard.write_bytes(raw[:-4]+struct.pack('<f',2.))
            self.assertNotEqual(before['sha256'],weight_identity(path)['sha256'])
            size=struct.unpack('<Q',raw[:8])[0];header=raw[8:8+size].rstrip()
            duplicate=header[:-1]+b',"model.norm.weight":'+json.dumps(json.loads(header)['model.norm.weight']).encode()+b'}'
            shard.write_bytes(struct.pack('<Q',len(duplicate))+duplicate+raw[8+size:])
            with self.assertRaisesRegex(ValueError,'Duplicate JSON'):weight_identity(path)



if __name__=='__main__':unittest.main()
