"""CPU tests for visible-conditioned teacher targets and student gradients."""
import importlib.util
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if importlib.util.find_spec('torch') is not None:
    import torch
    from opd.methods import visopd
else:
    torch = None


@unittest.skipUnless(torch is not None, 'CPU PyTorch required')
class VisopdTests(unittest.TestCase):
    def setUp(self):
        p=patch.multiple(visopd,MASK=5,EOS=4)
        p.start()
        self.addCleanup(p.stop)

    def test_packed_visibility(self):
        mask=visopd.branch_mask(torch.tensor([2,5]),6,2,torch.float32)[0,0]
        self.assertEqual((mask[0]==0).nonzero().flatten().tolist(),[0,1,6,8,10])
        self.assertEqual((mask[1]==0).nonzero().flatten().tolist(),[0,1,2,3,4,7,9,11])

    def test_draw_split(self):
        p=torch.tensor([[0.,.25,0.,.75],[1.,0.,0.,0.]])
        self.assertEqual(visopd.draw(p,[.25,0.]).tolist(),[3,0])
        blocks,d=visopd.split_plan([0]*4,[0,1,2,3],[.6,.9,.8,.95],'suffix',4,random.Random(1))
        self.assertAlmostEqual(blocks[0][3],.568)
        self.assertEqual(len(d),1)
        self.assertEqual(visopd.split_plan([1]*4,[1,3],[.5]*4,'suffix',4,random.Random(1)),([],[]))
        self.assertEqual(visopd.split_plan([1]*4,[0,1,2,3],[1.]*4,'visible',4,random.Random(1)),([],[]))

    def test_one_hole_posterior(self):
        # P(0)=.6 P(1)=.4. Observing token 2 favors the alternative 4:1.
        m=torch.eye(6)[:4].clone()
        m[1]=torch.tensor([.6,.4,0,0,0,0])
        m[2]=torch.tensor([.8,0,.2,0,0,0])
        rec=[0,0,2,3]
        pos=[1,3]
        actual=[1.,.6,.2,1.]
        b,d=visopd.split_plan(rec,pos,actual,'visible',4,random.Random(1))
        self.assertEqual(d, [1] * 4)
        def step(index,previous,next_token):
            p=torch.zeros(4,6);p[:,index]=1
            return (p,torch.ones(4,dtype=torch.bool),torch.full((4,),next_token),
                    torch.full((4,),.8),torch.full((4,),previous))
        y,holes,failed=visopd.assemble(rec,pos,m,b,d,[step(2,1,2),step(1,2,1)],actual)
        self.assertEqual((holes,failed),(1,0))
        self.assertAlmostEqual(float(y[0,1]),8/11,places=6)
        self.assertAlmostEqual(float(y[1,1]),8/11,places=6)
        torch.testing.assert_close(y.sum(1),torch.ones(2))

    def test_early_stop_survival_and_gradient(self):
        m=torch.eye(6)[:4].clone()
        m[0]=torch.tensor([.2,0.,0.,0.,.8,0.])
        a=[.2,1,1,1]
        b,d=visopd.split_plan([0,1,2,3],range(4),a,'suffix',4,random.Random(2))
        step=(torch.ones(1,6)/6,torch.tensor([False]),torch.tensor([2]),torch.tensor([.2]),torch.tensor([4]))
        y,_,_=visopd.assemble([0,1,2,3],list(range(4)),m,b,d,[step]*3,a)
        torch.testing.assert_close(y.sum(-1),torch.tensor([1.,.2,.2,.2]))
        z=torch.randn_like(y,requires_grad=True)
        loss=-(z.log_softmax(-1)*y).sum()/4
        loss.backward()
        torch.testing.assert_close(z.grad,(z.softmax(-1)*y.sum(1,keepdim=True)-y)/4)

    @unittest.skipUnless(importlib.util.find_spec('transformers'), 'Qwen3 requires Transformers')
    def test_tiny_qwen_uses_real_kv(self):
        from transformers import Qwen3Config,Qwen3ForCausalLM
        from opd.methods.common import Reconstruction
        torch.manual_seed(63)
        config=Qwen3Config(vocab_size=6,num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,
                           hidden_size=16,intermediate_size=24,head_dim=8)
        config._attn_implementation='eager'
        net=Qwen3ForCausalLM(config).eval().requires_grad_(False)
        scorer=SimpleNamespace(model=net,identity={'sha256':'test'},seconds=0.,attest=lambda:None)
        pos=(0,1,2,3,5,7)
        rec=Reconstruction((0,1,2,3,0,0,2,3,4),(5,5,5,5,0,5,2,5,5),pos,(1,2,1))
        s=dict(prompt_ids=[0,1],reconstruction=rec,teacher_weight_version='test',loss_seed=2)
        clean=torch.tensor([0,1,0,1,2,3,0,0,2,3])
        base=net(clean[None],use_cache=False).logits[0][torch.tensor(pos)+1]
        t=torch.randn(6,6,requires_grad=True)
        for arm in ['dense','suffix','visible']:
            cfg={'arm':arm,'right_paths':4}
            y,stats=visopd.teacher_targets(scorer,s,t,cfg)
            self.assertEqual(stats['teacher_request']['visopd_arm'], arm)
            self.assertFalse(y.requires_grad)
            if arm=='dense':
                torch.testing.assert_close(y,visopd.probability(base))
            if arm=='suffix':
                torch.testing.assert_close(y[-2:],visopd.probability(base[-2:]))
                # Same suffix labels and metadata with the unused final draw restored.
                full_draw=visopd.branch_scores
                with patch.object(visopd,'branch_scores',lambda *args, **kw: full_draw(*args)):
                    ref,meta=visopd.teacher_targets(scorer,s,t,cfg)
                self.assertTrue(torch.equal(y,ref))
                self.assertEqual(stats,meta)
            self.assertTrue((y>=0).all() and (y.sum(1)<=1.00001).all())
            loss,_=visopd.loss(scorer,s,t,cfg)
            self.assertTrue(torch.isfinite(torch.autograd.grad(loss,t)[0]).all())
            self.assertFalse(any(p.grad is not None for p in net.parameters()))
        # Teacher branch input is forced by an unambiguous split. Compare with a standalone prefix.
        payload=net(clean[None],use_cache=True)
        logits=payload.logits[0,1:9].clone()
        logits[0].fill_(-torch.inf);logits[0,2]=1.
        logits[5].fill_(-torch.inf);logits[5,1]=1.
        steps=visopd.branch_scores(net,payload.past_key_values,clean,2,rec.response,logits,[0,5],pos,random.Random(1))
        for i,(prefix,first) in enumerate([([0,1],2),([0,1,0,1,2,3,0],1)]):
            path=prefix+[first]
            for k in range(3 if i==0 else 2):
                expected=visopd.probability(net(torch.tensor([path])).logits[0,-1])
                torch.testing.assert_close(steps[k][0][i],expected,atol=1e-6,rtol=1e-5)
                path.append(int(steps[k][2][i]))


if __name__=='__main__':
    unittest.main()
