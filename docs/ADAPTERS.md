# Running an external method

The public library contains no third-party model, weights, images, hidden API, or credentials. Install upstreams in separate environments, read their terms and trust their code before using them. The default action prints a JSON argument vector. Add `--execute` only after inspecting it. Commands require weights and an explicitly selected dataset at planning time. All paths below are examples.

| Method | Upstream working directory | Output maps | Local verification |
|---|---|---|---|
| [CasMVSNet](https://github.com/alibaba/cascade-stereo/tree/master/CasMVSNet) | CasMVSNet directory containing test.py | depth PFM, confidence PFM | argument and file-format fixtures |
| [MVSFormer++](https://github.com/maybeLx/MVSFormerPlusPlus/tree/bdd980cfbae9a863b5489e2ed973612b192d11a5) | project root | depth PFM, confidence NPY | argument and file-format fixtures |
| Optional GMCE S12 | compatible separately installed gmce_mvs project | depth PFM, confidence NPY | argument and file-format fixtures |

No full neural-network run has been verified in this release. Installing MVSlib does not provide access to the optional GMCE implementation. All three adapters accept paths. Only the optional GMCE adapter needs the separate implementation and branch weights. General-purpose CPU examples work without any of the three.

## Plan

For the two public baselines, supply the data parent directory and a plain list with one authorized scene directory name per line. The list is mandatory to avoid silently evaluating unrelated scenes. Use the appropriate Python interpreter and model checkpoint for each. Preserve the upstream DTU input layout, including its depth bounds. Test a small permitted list before scaling.

~~~bash
mvslib upstream casmvsnet --repo vendor/cascade-stereo/CasMVSNet \
  --python /opt/cas/bin/python --scene data/dtu --scene-list scenes.txt \
  --weights weights/cas.ckpt --out runs/cas
mvslib upstream mvsformer++ --repo vendor/MVSFormerPlusPlus \
  --python /opt/former/bin/python --scene data/dtu --scene-list scenes.txt \
  --weights weights/former.pth --out runs/former
~~~

The adapters choose upstream Python filters for depth export. They may also run upstream post-processing. Thresholds, scaling, and cropping can vary. Never reuse an existing output directory. Verify the upstream camera and saved image dimensions before comparing. Pin the upstream revision and record the checkpoint digest in actual studies.

For a local GMCE installation, supply a **single scene**. Its calibrated input and model contract must be valid for that installation.

~~~bash
mvslib upstream gmce --repo vendor/gmce --upstream vendor/MVSFormerPlusPlus \
  --scene data/example --weights weights/former.pth --branch weights/branch.pt \
  --python /opt/gmce/bin/python --out runs/branch
~~~

## Reuse predictions without re-running networks

Point the fusion command at the exported scene folder that contains the **rescaled** cameras and images. Supply a pair file with identical physical IDs. Depths are camera-Z millimetres. A confidence file is mandatory at each pixel resolution. Re-using an input camera before resizing can corrupt the point cloud.

~~~bash
mvslib fuse runs/former/example runs/refused \
  --pair-file data/dtu/example/pair.txt --config configs/base.json
mvslib evaluate runs/refused/cloud.ply data/example/reference.npy
~~~

The reader accepts 8-digit stems, depth_est/*.pfm, confidence/*.npy or *.pfm, images/*.jpg or *.png, cams/*_cam.txt. PFM must be grayscale with scale ±1. The numerical scale of confidence varies across methods. Use raw scores only within a calibrated protocol. Input images must already be undistorted. Use consistent camera units and validate the world frame externally.

For a fair comparison hold camera IDs, source graph, dimensions, scale, masks, fusion thresholds and reference samples fixed. The common CPU fusion keeps the original reference point when sufficient sources pass. It does not implement the Fusibile algorithm. Scores use unmasked aligned nearest neighbors. Do not combine them with official DTU scores.
