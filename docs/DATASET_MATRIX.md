# Dataset and score support

Use the published access procedures and terms. Record split membership,
ordered physical views, calibration transforms, units and reference identity
in each experiment. MVSlib accepts prepared calibrated scenes.

| Dataset | Access and conversion | Scale and evaluation |
|---|---|---|
| DTU | Prepare RGB, cameras and pairs, or use the existing DTU TRAIN reader. Install evaluation assets separately. [DTU data and protocol](https://roboimagedata.compute.dtu.dk/?page_id=36) | Millimetres. Seal scans, illumination and physical source order. Seeded laser/observation-mask/plane on authorized TRAIN. |
| Tanks and Temples | Convert the selected calibrated reconstruction and record the released alignment. [Official data](https://www.tanksandtemples.org/download/) | Preserve the published alignment and split. Aligned diagnostics and externally supplied official receipts. |
| ETH3D | Use the published image undistortion and calibration or record your conversion. [ETH3D formats](https://www.eth3d.net/documentation) | Preserve image IDs, frame, scale and evaluation region. Aligned diagnostics and external receipts. |
| BlendedMVS | Prepare aligned RGB and labels from the chosen author release. [Author dataset](https://github.com/YoYo000/BlendedMVS) | Use a consistent conversion for translations and depth. Prepared-scene train/infer and aligned diagnostics. Native converter and split verification are pending. |
| Industrial CAD | Provide calibrated RGB, CAD or laser samples, and a separately sealed datum transform and ROI. | Fix the view budget, frame, scale and query set. Limited-view/industrial track. |
| D405 | Supply rectified RGB and calibrated transforms. Store sensor depth as a separate reference with its validity mask. | Record units, sensor-to-scene scale and depth alignment. Prepared-scene support. Raw capture conversion is caller-owned. |
| ScanNet | Follow the official access procedure and export RGB, pose and optional aligned depth. [ScanNet](https://github.com/ScanNet/ScanNet) | Convert camera-to-world to world-to-camera, fix metric scale and split by scene. Prepared-scene extension only. |
| Custom calibrated RGB | Use the public calibrated scene layout. | Declare mm, cm or m and preserve ordered physical IDs. Native train/infer and aligned diagnostics. |

Start with the [data contract](PYTORCH.md). Transform intrinsics with RGB crop
or resize. Training uses a depth label aligned to each reference RGB and a
Boolean mask where needed. Split by scene before creating pair lists. A new
loader can return an MVSBatch and use collate_mvs for padded view slots.
See the [executable calibration example](RESEARCH_INTEGRATION.md).
