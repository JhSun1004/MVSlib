import importlib.util
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

if importlib.util.find_spec("torch") is None or importlib.util.find_spec("yaml") is None:
    raise unittest.SkipTest("Install the torch extra for PyTorch tests")

import torch
from torch import nn

from mvslib.benchmark import read_cloud
from mvslib.neural import Prediction, StagePrediction, build_model, collate_mvs, register
from mvslib.neural.config import load_config
from mvslib.neural.datasets import CalibratedScene, DTUTrainingScan
from mvslib.neural.engine import fuse, infer, train
from mvslib.neural.evaluation import point_metrics
from mvslib.neural.geometry import scale_intrinsics, warp
from mvslib.neural.hypotheses import adaptive, inverse
from mvslib.neural.losses import depth_supervision
from mvslib.neural.matching import groupwise_correlation, variance, weighted
from mvslib.neural.readout import masked_probability
from mvslib.scene import demo_scene


class Geometry(unittest.TestCase):
    def test_analytic_translation_and_gradcheck(self):
        K = torch.eye(3,dtype=torch.float64)[None]
        ref = torch.eye(4,dtype=torch.float64)[None]
        src = ref.clone()
        src[:,0,3] = .25
        # Pixel intensity is the x coordinate. Translation displaces x by tx/Z.
        image = torch.arange(5,dtype=torch.float64).repeat(3,1)[None,None].requires_grad_()
        z = torch.tensor([[.5,1.]],dtype=torch.float64,requires_grad=True)
        warped, valid = warp(image,z,K,K,ref,src)
        torch.testing.assert_close(warped[0,0,:,1,1], torch.tensor([1.5,1.25],dtype=torch.float64))
        self.assertFalse(valid[...,4].any())
        self.assertTrue(torch.autograd.gradcheck(
            lambda image,z: warp(image,z,K,K,ref,src)[0][...,1:3],(image,z),
        ))
        inverse_z = inverse(torch.tensor([[.5,2.]]),5,(3,5))
        self.assertTrue((inverse_z[:,1:] > inverse_z[:,:-1]).all())
        self.assertFalse(torch.allclose(inverse_z[:,1]-inverse_z[:,0],inverse_z[:,-1]-inverse_z[:,-2]))

    def test_identity_mask_and_pixel_dependent_axis(self):
        K = torch.tensor([[[10.,0,1],[0,12.,2],[0,0,1]]])
        T = torch.eye(4)[None]
        image = torch.arange(15,dtype=torch.float32).reshape(1,1,3,5)
        z = torch.linspace(.2,1,45).reshape(1,3,3,5)
        mask = torch.ones(1,3,5,dtype=torch.bool)
        mask[:,1,2] = False
        out, valid = warp(image,z,K,K,T,T,mask)
        expected = image * mask
        torch.testing.assert_close(out,expected[:,:,None].expand_as(out))
        self.assertEqual(valid.sum().item(),42)
        scaled = scale_intrinsics(K,.25,.5)
        torch.testing.assert_close(scaled[0,:2,2],torch.tensor([.25,1.]))

    def test_author_flash_layout_sdpa_matches_unfused_attention(self):
        from mvslib.neural.author_former import flash_layout_sdpa

        rng = torch.Generator().manual_seed(29)
        q = torch.randn((1,7,2,4),generator=rng,dtype=torch.float64)
        k,v = [torch.randn((1,9,2,4),generator=rng,dtype=torch.float64) for _ in range(2)]
        scale = .23
        expected = torch.einsum("blhu,bmhu->bhlm",q,k).mul(scale).softmax(-1)
        output = torch.einsum("bhlm,bmhu->blhu",expected,v)
        torch.testing.assert_close(flash_layout_sdpa(q,k,v,softmax_scale=scale),output,atol=1e-12,rtol=1e-12)

    def test_author_attention_scope_restores_attributes_when_forward_raises(self):
        from types import SimpleNamespace
        from mvslib.neural.author_former import _attention_scope
        upstream=SimpleNamespace(available=False)
        with self.assertRaises(RuntimeError):
            with _attention_scope(upstream,{"available":True,"callback":len}):
                self.assertTrue(upstream.available)
                with _attention_scope(upstream,{"callback":sum}):
                    self.assertIs(upstream.callback,sum)
                self.assertIs(upstream.callback,len)
                raise RuntimeError("fixture")
        self.assertFalse(upstream.available)
        self.assertFalse(hasattr(upstream,"callback"))

    def test_variance_interior_matches_published_population_formula(self):
        # Shared interior where all author plane-sweep projections are valid.
        x = torch.arange(1,25,dtype=torch.float32).reshape(1,3,2,2,1,2)
        ref = x[:,0]
        valid = torch.ones(1,2,2,1,2,dtype=torch.bool)
        official_formula = x.square().mean(1) - x.mean(1).square()
        actual = variance(ref,x[:,1:],valid,torch.ones(1,2,dtype=torch.bool))
        torch.testing.assert_close(actual,official_formula)
        corr = groupwise_correlation(ref,x[:,1:],groups=2)
        masked = weighted(ref,corr,torch.zeros_like(valid),None)
        self.assertEqual(masked.abs().sum().item(),0)

    def test_all_invalid_probability_no_nan_in_backward(self):
        x = torch.randn(2,3,4,5,requires_grad=True)
        valid = torch.zeros_like(x,dtype=torch.bool)
        valid[1,1] = True
        probability = masked_probability(x,valid)
        probability.square().sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertEqual(probability[0].sum().item(),0)
        torch.testing.assert_close(probability[1,1],torch.ones(4,5))


class NeuralPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.scene = self.root/"scene"
        demo_scene(self.scene)
        self.data = CalibratedScene(self.scene,sources=2,supervised=True)
        self.options = dict(width=4,regularizer_width=4,regularizer_levels=2)

    def test_models_and_ablation_backpropagate(self):
        batch = self.data[2]
        for name,depths,overrides in (
            ("mvsnet",[8],dict(hypothesis="inverse")),
            ("casmvsnet",[8,6,4],dict(
                hypothesis="adaptive",aggregation="groupwise_correlation",regression="local_peak",
            )),
        ):
            with self.subTest(model=name):
                model = build_model(name,depths=depths,retain_evidence=True,**overrides,**self.options)
                result = model(batch)
                self.assertEqual(result.depth.shape,batch.target.shape)
                self.assertEqual(len(result.stages),len(depths))
                for stage in result.stages:
                    self.assertEqual(stage.evidence.shape[1],2)
                    self.assertEqual(stage.features.shape[1],3)
                    self.assertEqual(stage.pre_regularization.shape[2:],stage.logits.shape[1:])
                    self.assertTrue((stage.evidence.masked_select(~stage.view_support[:,:,None])==0).all())
                    self.assertTrue(torch.isfinite(stage.logits).all())
                    torch.testing.assert_close(stage.probability.sum(1),stage.candidate_valid.any(1).float())
                loss,_,count = depth_supervision(batch,result)
                self.assertGreater(count.item(),0)
                loss.backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
                self.assertGreater(sum(p.grad.abs().sum().item() for p in model.extract.parameters()),0)
    def test_ucsnet_uncertainty_and_unet_backward(self):
        batch = self.data[2]
        model = build_model("ucsnet",depths=[8,6,4],**self.options)
        result = model(batch)
        self.assertEqual([stage.stride for stage in result.stages],[4,2,1])
        self.assertEqual([stage.candidates.requires_grad for stage in result.stages],[False]*3)
        loss,_,count = depth_supervision(batch,result)
        self.assertGreater(count.item(),0)
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_cost_builder_contract_and_layout_validation(self):
        from mvslib.neural.volume import WarpedVolume, plane_sweep

        calls=[]
        @register("volume","fixture_contract_probe")
        def fixture_volume(request):
            calls.append(request.candidates.shape)
            volume=plane_sweep(request)
            return WarpedVolume(volume.sources,volume.support.float())

        batch=self.data[2]
        model=build_model("mvsnet",depths=[8],volume="fixture_contract_probe",**self.options)
        with self.assertRaisesRegex(ValueError,"incompatible source grid or mask"):
            model(batch)
        self.assertEqual(calls[0][1],8)
        with self.assertRaisesRegex(ValueError,"requires warped_features"):
            build_model("mvsnet",matching="groupwise_correlation",aggregation="variance",**self.options)

    def test_frozen_inference_keeps_checkpoint_and_limits_nominal_work(self):
        config=dict(model="mvsnet",model_options=dict(depths=[8],**self.options),
                    data=dict(sources=2),training=dict(steps=1))
        path=self.root/"frozen-training"
        train(config,[self.scene],path)
        checkpoint=path/"model.ckpt"
        with self.assertRaisesRegex(ValueError,"budget exceeded"):
            infer(config,self.scene,self.root/"too-small",checkpoint,
                  frozen_overrides={},max_warp_cells=1)
        a=infer(config,self.scene,self.root/"frozen-first",checkpoint,
                frozen_overrides={},max_warp_cells=1_000_000)
        b=infer(config,self.scene,self.root/"frozen-second",checkpoint,
                frozen_overrides={"regression":"local_peak","confidence":"entropy"},max_warp_cells=1_000_000)
        self.assertEqual(a["checkpoint_sha256"],b["checkpoint_sha256"])
        self.assertEqual(a["nominal_warp_cells"],b["nominal_warp_cells"])
        with self.assertRaisesRegex(ValueError,"Frozen overrides"):
            infer(config,self.scene,self.root/"rejected",checkpoint,
                  frozen_overrides={"regularizer":"costregnet"},max_warp_cells=1_000_000)
        with self.assertRaisesRegex(ValueError,"changes the declared representation"):
            infer(config,self.scene,self.root/"different-evidence",checkpoint,
                  frozen_overrides={"matching":"groupwise_correlation"},max_warp_cells=1_000_000)

    def test_candidate_override_changes_slot_count_and_preserves_gradients(self):
        batch = self.data[2]
        model = build_model("mvsnet",depths=[8],**self.options).eval()
        axis = torch.tensor([[.47,.51,.55,.62,.64]],requires_grad=True)
        valid = torch.tensor([[True,True,False,True,True]])
        result = model(batch,candidate_overrides={4:(axis,valid)})
        stage, = result.stages
        self.assertEqual(stage.candidates.shape[1],5)
        self.assertFalse(stage.proposal_valid[:,2].any())
        self.assertFalse(stage.probability[:,2].any())
        result.depth.sum().backward()
        self.assertGreater(axis.grad.abs().sum(),0)
        self.assertEqual(axis.grad[0,2],0.)
        with self.assertRaisesRegex(ValueError,"existing integer"):
            model(batch,candidate_overrides={2:axis})

    def test_uncertainty_axis_is_spatial_and_ordered(self):
        axis = torch.tensor([.5,.75,1.])[None,:,None,None].expand(1,3,1,2)
        probability = torch.tensor([[.9,0],[.1,.1],[0,.9]])[None,:,None]
        valid = torch.ones_like(axis,dtype=torch.bool)
        stage = StagePrediction(
            1,torch.eye(3)[None,None],axis,valid,valid[:,None],probability.log(),
            probability,(axis*probability).sum(1),probability.max(1).values,valid,
        )
        samples = adaptive(torch.tensor([[.4,1.1]]),5,(1,2),stage)
        self.assertTrue((samples[:,1:] > samples[:,:-1]).all())
        self.assertFalse(torch.allclose(samples[...,0],samples[...,1]))

    def test_padding_does_not_change_valid_prediction(self):
        batch = self.data[2]
        template = {
            name: torch.cat((getattr(batch,name),getattr(batch,name)[:,:1]),dim=1)
            for name in ("rgb","K","world_to_camera")
        }
        template["K"][:,-1] = 0
        template["world_to_camera"][:,-1] = 0
        template["rgb"][:,-1] = float("nan")
        padded = replace(
            batch,**template,view_ids=torch.cat((batch.view_ids,torch.tensor([[-1]])),dim=1),
            view_valid=torch.tensor([[True,True,True,False]]),
        )
        model = build_model("mvsnet",depths=[8],**self.options).eval()
        with torch.no_grad():
            torch.testing.assert_close(model(batch).depth,model(padded).depth)

    def test_collate_variable_view_training(self):
        small = CalibratedScene(self.scene,sources=1,supervised=True)[0]
        large = self.data[1]
        batch = collate_mvs([small,large])
        self.assertEqual(batch.view_ids.shape,(2,3))
        self.assertEqual(batch.view_valid[0].tolist(),[True,True,False])
        self.assertEqual(batch.view_ids[0,-1].item(),-1)
        self.assertEqual(batch.target.shape,(2,60,88))
        model = build_model("mvsnet",depths=[8],**self.options)
        loss,_,_ = depth_supervision(batch,model(batch))
        loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()))

    def test_confidence_variants_keep_invalid_pixels_zero(self):
        from mvslib.neural import resolve

        p = torch.tensor([[[[.5,0],[1.,0]],[[.5,0],[0.,0]]]])
        peak = resolve("confidence","peak")(p)
        entropy = resolve("confidence","entropy")(p)
        torch.testing.assert_close(peak,torch.tensor([[[.5,0],[1,0]]]))
        torch.testing.assert_close(entropy,torch.tensor([[[0.,0],[1,0]]]))

    def test_full_model_registration(self):
        @register("model","test_constant_depth")
        class ConstantDepth(nn.Module):
            def forward(self,batch):
                depth = batch.rgb[:,0,0] * 0 + batch.bounds[:,0,None,None]
                return Prediction(depth,torch.ones_like(depth))
        batch = self.data[0]
        result = build_model("test_constant_depth")(batch)
        loss,_,count = depth_supervision(batch,result)
        self.assertGreater(loss.item(),0)
        self.assertGreater(count.item(),0)

    def test_dtu_train_physical_ids_camera_and_label_grid(self):
        dturoot = self.root/"dtu"
        cameras = dturoot/"Cameras/train"
        images = dturoot/"Rectified/scan_demo_train"
        labels = dturoot/"Depths_raw/scan_demo"
        for folder in (cameras,images,labels):
            folder.mkdir(parents=True)
        (cameras.parent/"pair.txt").write_text("2\n8\n1 2 1.0\n2\n1 8 1.0\n")
        for view in (8,2):
            (cameras/f"{view:08d}_cam.txt").write_bytes((self.scene/"cams"/f"{view:08d}_cam.txt").read_bytes())
            Image.new("RGB",(640,512),(view,0,0)).save(images/f"rect_{view+1:03d}_3_r5000.png")
            depth = np.full((1024,1280),500+view,dtype="<f4")
            (labels/f"depth_map_{view:04d}.pfm").write_bytes(b"Pf\n1280 1024\n-1\n"+depth.tobytes())
            Image.new("L",(1280,1024),255).save(labels/f"depth_visual_{view:04d}.png")
        scan = DTUTrainingScan(dturoot,"scan_demo",depth_count=41,interval_scale=1.)
        part = scan[0]
        self.assertEqual(part.view_ids.tolist(),[[8,2]])
        self.assertEqual(part.rgb.shape,(1,2,3,512,640))
        self.assertEqual(part.K[0,0,0,0].item(),400)
        self.assertAlmostEqual(part.world_to_camera[0,0,0,3].item(),.06)
        torch.testing.assert_close(part.bounds,torch.tensor([[.45,.65]]))
        self.assertAlmostEqual(part.target[0,311,256].item(),.508)
        self.assertTrue(part.target_valid.all())

    def test_config_inheritance_and_cycle(self):
        (self.root/"base.yaml").write_text("model: mvsnet\ndata: {unit: mm, sources: 2}\n")
        child = self.root/"child.yaml"
        child.write_text("extends: base.yaml\ndata: {sources: 3}\n")
        self.assertEqual(load_config(child)["data"],dict(unit="mm",sources=3))
        child.write_text("extends: child.yaml\n")
        with self.assertRaises(ValueError):
            load_config(child)

    def test_metric_query_gains_and_losses(self):
        ref = np.array([[0,0,0],[0,0,1.]])
        score = point_metrics(ref[1:],ref,thresholds_mm=[.5],baseline=ref[:1])
        self.assertEqual(score["thresholds"][0]["new"],1)
        self.assertEqual(score["thresholds"][0]["lost"],1)
        self.assertEqual(score["thresholds"][0]["net"],0)

    def test_plugin_loss_and_parameter_group_survive_resume(self):
        @register("loss","test_scaled_depth")
        def scaled_depth(batch,prediction,scale):
            loss,error,count = depth_supervision(batch,prediction)
            return scale*loss,error,count

        config = dict(
            model="mvsnet",seed=123,model_options=dict(depths=[8],**self.options),
            data=dict(sources=2),training=dict(
                steps=2,loss="test_scaled_depth",scale=2,freeze=["extract"],
                parameter_groups=[dict(prefix="regularize",lr=.002)],
            ),
        )
        torch.manual_seed(123)
        initial = build_model("mvsnet",**config["model_options"]).state_dict()
        train(config,[self.scene],self.root/"grouped")
        checkpoint = self.root/"grouped/model.ckpt"
        config["training"]["steps"] = 3
        report = train(config,[self.scene],self.root/"grouped-resume",resume=checkpoint)
        final = torch.load(self.root/"grouped-resume/model.ckpt",weights_only=True)
        self.assertEqual(report["initial_step"],2)
        self.assertEqual(final["optimizer"]["param_groups"][0]["lr"],.002)
        for name in dict(build_model("mvsnet",**config["model_options"]).named_parameters()):
            if name.startswith("extract."):
                torch.testing.assert_close(final["model"][name],initial[name],rtol=0,atol=0)
        self.assertTrue(any(not torch.equal(initial[n],w) for n,w in final["model"].items()
                            if n.startswith("regularize.")))

    def test_small_sample_overfit_resume_export_and_fusion(self):
        config = dict(
            model="mvsnet",seed=123,
            model_options=dict(depths=[12],**self.options),
            data=dict(sources=2),fusion=dict(votes=1,z_threshold=12),
            training=dict(steps=60,lr=.003,capture_step_stats=True),
        )
        events = []
        train(config,[self.scene],self.root/"train",event_sink=events.append)
        self.assertEqual(len(events),60)
        self.assertEqual(len((self.root/"train/steps.jsonl").read_text().splitlines()),60)
        first = json.loads((self.root/"train/first_update.json").read_text())
        self.assertGreater(first["grad_l2"],0)
        self.assertGreater(first["changed_tensors"],0)
        ckpt = self.root/"train/model.ckpt"
        resumed = {**config,"training":{**config["training"],"steps":70}}
        train(resumed,[self.scene],self.root/"resume",resume=ckpt)
        train(resumed,[self.scene],self.root/"direct")
        state = torch.load(self.root/"resume/model.ckpt",weights_only=True)
        direct = torch.load(self.root/"direct/model.ckpt",weights_only=True)
        for key, value in state["model"].items():
            torch.testing.assert_close(value,direct["model"][key],atol=0,rtol=0)
        errors = [row["depth_mae_mm"] for row in state["history"]]
        self.assertLess(np.mean(errors[-5:]),.7*np.mean(errors[:5]))
        infer(config,self.scene,self.root/"maps",ckpt)
        report = fuse(config,self.scene,self.root/"maps",self.root/"fusion")
        points = read_cloud(self.root/"fusion/cloud.ply")
        self.assertEqual(len(points),report["points"])
        self.assertGreater(len(points),100)
        self.assertFalse(any(x.startswith("labels/") for x in json.loads((self.root/"maps/inputs.json").read_text())))


if __name__ == "__main__":
    unittest.main()
