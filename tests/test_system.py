import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import csv
import numpy as np
from mvslib import register,resolve
from mvslib.scene import load_scene,demo_scene,backproject,project
from mvslib.core import Config,infer
from mvslib.benchmark import fit, run, compare, read_cloud, metrics, pfm, import_depths
from mvslib.cli import catalog
from mvslib.adapters import plan


class System(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.data=self.root/'scene'
        demo_scene(self.data)
        self.views,self.pairs=load_scene(self.data)
        self.cfg=Config(slots=21)

    def test_id_mapping_and_reprojection(self):
        self.assertEqual(list(self.views),[8,2,11,7,3])
        v=self.views[8]
        d=np.full(v.rgb.shape[:2],500.)
        xy,z,_=project(v,backproject(v,d))
        np.testing.assert_allclose(xy,np.indices(d.shape)[::-1].transpose(1,2,0),atol=1e-6)
        np.testing.assert_allclose(z,d)

    def test_reject_repeated_source(self):
        p=self.data/'pair.txt'
        rows=p.read_text().splitlines()
        rows[2]='2 7 1 7 1'
        p.write_text('\n'.join(rows))
        with self.assertRaises(ValueError):load_scene(self.data)

    def test_registry_and_bounds(self):
        with self.assertRaises(ValueError):Config(readout='undefined')
        with self.assertRaises(ValueError):Config(sources=1,votes=2)
        with self.assertRaises(ValueError):Config(temperature=0)
        with self.assertRaises(ValueError):register('readout','map')(lambda x:x)
        self.assertGreater(resolve('candidate','inverse')(self.cfg)[1],self.cfg.near)

    def test_all_invalid_and_strong_peak(self):
        z=np.array([1.,2.,3.])
        x=np.full((3,2,1),np.inf)
        x[1,1,0]=0
        for name in ('expectation','map','peak_local'):
            d,p=infer(x,z,Config(readout=name))
            self.assertEqual((d[0,0],p[0,0]),(0,0))
            self.assertEqual((d[1,0],p[1,0]),(2,1))

    def test_reference_is_not_prediction_input(self):
        ref=self.data/'reference.npy'
        ref.unlink()
        for p in (self.data/'labels').glob('*'):p.unlink()
        a,_=run(self.data,self.root/'out',self.cfg)
        self.assertGreater(a['points'],10000)
        self.assertNotIn('overall_mm',a)
        with self.assertRaises(FileExistsError):run(self.data,self.root/'out',self.cfg)

    def test_compare_and_determinism(self):
        p=self.root/'a.json'
        p.write_text('{"slots":21}')
        runs=compare(self.data,self.root/'exp',self.data/'reference.npy',[p,p])
        self.assertEqual(runs[1]['net'],0)
        self.assertEqual(runs[1]['retained'],1.)
        self.assertGreater(runs[0]['f2'],.97)
        for name in ['cloud.ply','inputs.json']:
            self.assertEqual(*[(self.root/'exp'/arm/name).read_bytes() for arm in ('00','01')])

    def test_temperature_fit(self):
        r=fit(self.data,self.cfg,self.root/'fit')
        self.assertLessEqual(r['nll_after'],r['nll_before'])
        self.assertGreater(r['samples'],20000)

    def test_pfm_npy_mixed_export(self):
        (self.data/'confidence').mkdir()
        (self.data/'depth_est').mkdir()
        for i in self.views:
            arr=np.load(self.data/'labels'/f'{i:08d}.npy').astype('<f4')
            head=b'Pf\n88 60\n-1.0\n'
            (self.data/'depth_est'/f'{i:08d}.pfm').write_bytes(head+np.flipud(arr).tobytes())
            if i%2:np.save(self.data/'confidence'/f'{i:08d}.npy',np.ones_like(arr))
            else:(self.data/'confidence'/f'{i:08d}.pfm').write_bytes(head+np.ones_like(arr).tobytes())
        depth=import_depths(self.data,self.views)
        self.assertEqual(len(depth),5)
        score,_=run(self.data,self.root/'remix',self.cfg,self.data/'reference.npy',external=True)
        self.assertGreater(score['f@2'],.99)
        self.assertEqual(score['mode'],'external')
        p=self.root/'big.pfm'
        p.write_bytes(b'Pf\n2 2\n1\n'+np.array([3,4,1,2],dtype='>f4').tobytes())
        np.testing.assert_array_equal(pfm(p),[[1,2],[3,4]])

    def test_ply_and_thresholds(self):
        f=self.root/'test.ply'
        f.write_text('ply\nformat ascii 1.0\nelement vertex 1\nproperty float z\nproperty float x\nproperty float y\nend_header\n3 1 2\n')
        pts=read_cloud(f)
        np.testing.assert_array_equal(pts,[[1,2,3]])
        s,_=metrics(pts,pts+[0,0,2])
        self.assertEqual((s['f@2'],s['f@1'],s['overall_mm']),(1.,0.,2.))
        with self.assertRaises(ValueError):metrics(pts,np.zeros((0,3)))

    def test_other_modules(self):
        c=Config(slots=11,match='l2',aggregate='best_k',feature='rgb_grad',readout='expectation',
                 candidate='inverse',regularize='none',confidence='margin',fusion='unfiltered')
        a,_=run(self.data,self.root/'mixed',c)
        self.assertGreater(a['points'],10000)

    def test_external_plans(self):
        for f in ['test.py','a path.pth','branch.pt','gmce_mvs/__main__.py']:
            (self.root/f).parent.mkdir(exist_ok=True)
            (self.root/f).touch()
        ids=self.root/'scenes.txt'
        ids.write_text('scene\n')
        for m,flag in [('casmvsnet','--loadckpt'),('mvsformer++','--resume'),('gmce','--branch-weights')]:
            a=plan(m,self.root,self.data if m=='gmce' else self.root,self.root/'dest',
                   self.root/'a path.pth',scene_list=ids,upstream=self.root,branch=self.root/'branch.pt')
            self.assertIn(flag,a['argv'])
            self.assertIn(str((self.root/'a path.pth').resolve()),a['argv'])
        self.assertFalse((self.root/'dest').exists())

    def test_catalog(self):
        rows=catalog()
        self.assertGreaterEqual(len(rows),50)
        self.assertEqual(len({r['name'] for r in rows}),len(rows))
        for r in rows:
            self.assertTrue(r['paper'].startswith('https://'))
            if r['code']: self.assertTrue(r['code'].startswith('https://github.com/'))
            self.assertIn(r['status'],('indexed','adapter'))

if __name__=='__main__':
    unittest.main()
