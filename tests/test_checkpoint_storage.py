from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from opd.checkpoint import CheckpointStore,atomic_text,verify_model_source


class CheckpointStorageTests(unittest.TestCase):
    def fixture(self, root):return CheckpointStore(root,{'run_id':'synthetic-storage-test','code':'fixture'})

    def save(self, store, number, **kwargs):
        pending=store.begin(number,kind=kwargs.get('kind','full'))
        (pending/'actor').mkdir();(pending/'actor/state.bin').write_bytes(bytes([number%256])*17)
        return store.publish(pending,round_number=number,
            progress={'optimizer_step':16*number,'sample_position':128*number},**kwargs)

    def test_interrupted_payload_keeps_previous_complete_checkpoint(self):
        with tempfile.TemporaryDirectory() as root:
            store=self.fixture(root);old,manifest=self.save(store,10)
            pending=store.begin(20);(pending/'half.bin').write_bytes(b'partial')
            self.assertEqual(store.latest()[0],old)
            with self.assertRaises(ValueError):store.verify(pending)
            self.assertEqual(store.verify(old)['checkpoint_id'],manifest['checkpoint_id'])

    def test_failure_between_publication_and_latest_keeps_old_pointer(self):
        with tempfile.TemporaryDirectory() as root:
            store=self.fixture(root);old,_=self.save(store,10)
            def fail_latest(path,text):
                if Path(path).name=='latest_checkpointed_iteration.txt':raise OSError('simulated crash')
                atomic_text(path,text)
            with patch('opd.checkpoint.atomic_text',side_effect=fail_latest):
                with self.assertRaises(OSError):self.save(store,20)
            self.assertEqual(store.latest()[0],old)
            store.verify(Path(root)/'global_step_20')
            self.assertEqual(store.prune_rolling(old),[])
            expected={'optimizer_step':320,'sample_position':2560}
            recovered,manifest=store.recover_published(20,expected_progress=expected)
            self.assertEqual(store.latest()[0],recovered)
            again,receipt=store.recover_published(20,expected_progress=expected,expected_id=manifest['checkpoint_id'])
            self.assertEqual(again,recovered);self.assertEqual(receipt,manifest)

    def test_publication_recovery_rejects_wrong_progress_and_preserves_newer_latest(self):
        with tempfile.TemporaryDirectory() as root:
            store=self.fixture(root);old,record=self.save(store,10);new,_=self.save(store,20)
            with self.assertRaises(ValueError):store.recover_published(10,expected_progress={'optimizer_step':1})
            store.recover_published(10,expected_progress=record['progress'])
            self.assertEqual(store.latest()[0],new)
            (old/'actor/state.bin').write_bytes(b'corrupt')
            with self.assertRaises(ValueError):store.recover_published(10,expected_progress=record['progress'])

    def test_model_archives_final_and_active_references_survive_rotation(self):
        with tempfile.TemporaryDirectory() as root:
            store=self.fixture(root);old,manifest=self.save(store,40)
            archive,_=self.save(store,50,kind='model',update_latest=False)
            latest,_=self.save(store,50)
            self.assertEqual(store.prune_rolling(latest,protected_ids=[manifest['checkpoint_id']]),[])
            self.assertEqual(store.prune_rolling(latest),['global_step_40'])
            store.verify(archive)
            final,_=self.save(store,483,permanent=True)
            self.assertEqual(store.prune_rolling(final),['global_step_50'])
            store.verify(archive);store.verify(final)

    def test_hash_identity_extra_file_and_overwrite_are_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            store=self.fixture(root);path,manifest=self.save(store,10)
            with self.assertRaises(FileExistsError):store.begin(10)
            with self.assertRaises(ValueError):store.verify(path,expected_id='wrong')
            with self.assertRaises(ValueError):CheckpointStore(root,{'run_id':'other'}).verify(path)
            (path/'extra').write_bytes(b'extra')
            with self.assertRaises(ValueError):store.verify(path)
            (path/'extra').unlink();(path/'actor/state.bin').write_bytes(b'changed')
            with self.assertRaises(ValueError):store.verify(path)

    def test_path_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            store=self.fixture(Path(root)/'checkpoints')
            with self.assertRaises(ValueError):store.verify(root)
            with self.assertRaises(ValueError):store.publish(root,round_number=10,progress={})

    def test_individually_valid_but_mixed_model_and_full_checkpoints_are_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            a=self.fixture(Path(root)/'a');b=self.fixture(Path(root)/'b')
            path,full=self.save(a,10)
            pending=b.begin(10);(pending/'other.bin').write_bytes(b'another valid model and optimizer')
            other_path,other=b.publish(pending,round_number=10,progress=full['progress'])
            model_store=CheckpointStore(Path(root)/'model',dict(full['identity'],source_checkpoint_id=full['checkpoint_id']))
            pending=model_store.begin(10,kind='model');(pending/'model.bin').write_bytes(b'independent weights')
            model_path,model=model_store.publish(pending,round_number=10,kind='model',update_latest=False,
                progress={'round':10,'optimizer_step':160,'source_checkpoint_id':full['checkpoint_id']})
            self.assertTrue(verify_model_source(a.verify(path),model_store.verify(model_path)))
            with self.assertRaises(ValueError):verify_model_source(b.verify(other_path),model_store.verify(model_path))
            for section,key,value in [('progress','source_checkpoint_id','wrong'),('identity','source_checkpoint_id','wrong'),
                                      ('progress','optimizer_step',161),('progress','round',11),('identity','run_id','other')]:
                import copy
                changed=copy.deepcopy(model);changed[section][key]=value
                with self.subTest(section=section,key=key),self.assertRaises(ValueError):verify_model_source(full,changed)


if __name__=='__main__':unittest.main()
