# 2DGS 叶片照片映射 · 第一版

本流程使用第 30,000 次迭代的完整高斯模型，把 `1789805870959.jpg` 的掩码区域映射到叶片前表面，并沿原高斯的切平面局部细分。最终模型使用 **WGS84 局部 ENU**，坐标单位为米。

## 运行准备

在 Windows PowerShell 中设置以下路径。每次运行会使用新的输出目录，可保留已有结果。

```powershell
Set-Location -LiteralPath 'D:\Data\2DGS_output\DjiData_All\2dgs'

$gsPython = 'D:\Software\miniconda\envs\lidar\python.exe'
$gsRun = ".\mask_mapping\run_$(Get-Date -Format 'yyyyMMdd_HHmmss')"
$gsModel = '.\point_cloud\iteration_30000\point_cloud.ply'
$gsImage = '.\images\1789805870959.jpg'
$gsPose = '.\images\airPont_24PYIZ4wKO_0_1789805870959_12.0.json'
$gsMask = '.\masks\1789805870959.png'
```

| 命令或变量 | 用途 |
| --- | --- |
| `Set-Location -LiteralPath` | 切换到项目根目录。后续以 `.\` 开头的路径相对于该目录解析。 |
| `$gsPython` | `lidar` 环境的 Python 可执行文件。PowerShell 的 `&` 用来执行该路径，Python 的 `-B` 用来禁用 `.pyc` 字节码缓存写入。 |
| `$gsRun` | 本次运行的输出根目录。`Get-Date -Format 'yyyyMMdd_HHmmss'` 用日期和时间生成目录名。各步骤的 `--output-dir` 应指向尚未创建的目录。 |
| `$gsModel` | 第 30,000 次迭代的原始完整 2DGS PLY，第 1 步和第 2 步使用这份模型。 |
| `$gsImage`、`$gsPose`、`$gsMask` | 同一张查询照片、它的初始位姿 JSON 和像素级掩码。换照片时一起更新这三个路径。 |

命令末尾的反引号是 PowerShell 的续行符，贴入终端时放在该行最后。

## 1. 配准完整模型到 WGS84 局部 ENU

用原始航拍照片的 EXIF GPS 与 `cameras.json` 中的重建相机中心拟合坐标变换。以 `1789799406000.jpg` 的 GPS 位置为 ENU 原点，使用 2 米的相机内点阈值，保留完整模型。

```powershell
& $gsPython -B '.\src\process_2dgs.py' `
  --images 'D:\Data\DjiData\拍摄带畸变参数\images_raw' `
  --cameras '.\cameras.json' `
  --input $gsModel `
  --origin-image '1789799406000.jpg' `
  --max-error-m 2 `
  --no-crop `
  --output-dir "$gsRun\wgs84"
```

输出目录 `$gsRun\wgs84` 包含完整模型 `point_cloud_wgs84_enu.ply` 和配准参数 `georeference.json`。

### 参数说明

| 参数 | 用途、范围和默认值 |
| --- | --- |
| `--images` | 存放原始航拍 JPEG 的目录。脚本读取当前目录中的 EXIF GPS，将照片文件名去掉扩展名后与 `cameras.json` 的 `img_name` 匹配。默认是命令中的 `images_raw` 路径。 |
| `--cameras` | 原始模型坐标系下的训练相机 JSON，配准使用每条记录的 `img_name` 和相机中心 `position`。默认是项目根目录的 `cameras.json`。 |
| `--input` | 配准前的原始 2DGS PLY，使用与 `--cameras` 一致的模型坐标系。默认是 `point_cloud\iteration_30000\point_cloud.ply`。 |
| `--origin-image` | 用作 ENU 原点的 JPEG 文件名，包含扩展名，必须在 `--images` 中有可用的 EXIF GPS。省略时按文件名排序，选第一张有可用 GPS 的 JPEG。命令固定使用 `1789799406000.jpg`，便于多次运行使用同一原点。 |
| `--max-error-m` | 配准内点的三维距离阈值，单位为米，默认 `2`，取有限正数。变换后的相机中心与对应 GPS 位置相距不超过该值时，计入配准内点。 |
| `--no-crop` | 只做配准，输出完整的 ENU PLY 与 `georeference.json`。若省略，脚本还会按相机包围盒导出裁剪模型，`--keep` 决定保留 `inside`（默认）或 `outside`。 |
| `--output-dir` | 输出目录。省略时，`--no-crop` 模式使用输入 PLY 同级的 `wgs84`，配准并裁剪模式使用同级的 `exif_pipeline`。 |

## 2. 精调查询图位姿并映射掩码

用查询图的 JSON 位姿选取 8 张邻近训练图。通过 `sparse\0` 中的 COLMAP 观测建立 2D–3D 对应，用 PnP 和 RANSAC 精调位姿。脚本根据遮挡和可见贡献记录每个掩码像素对应的高斯 ID。

如果邻近参考图无法通过位姿验证，脚本会把已有 COLMAP 三维点投影到查询图的初始视野，按预测的共视覆盖重选参考图，然后重新匹配和验证。

```powershell
& $gsPython -B '.\src\map_2dgs_mask.py' `
  --image $gsImage `
  --pose $gsPose `
  --mask $gsMask `
  --sparse '.\sparse\0' `
  --reference-images 'D:\Data\DjiData\拍摄带畸变参数\images_2560x1440' `
  --calibration 'D:\Data\DjiData\24PYIZ4wKO\calib_m4e.json' `
  --references 8 `
  --model $gsModel `
  --georeference "$gsRun\wgs84\georeference.json" `
  --output-dir "$gsRun\mapping"
```

输出目录 `$gsRun\mapping` 包含以下文件。

- `pose_refined.json`，精调后的相机位姿、内参和配准信息。
- `mask_mapping.npz`，掩码像素、表面深度、高斯 ID 和贡献权重。ID 对应 `--model` 指定的 PLY 中从 0 开始的顶点行号。
- `alignment_overlay.png`，原图、2DGS 渲染和叠加对比。

### 参数说明

| 参数 | 用途、范围和默认值 |
| --- | --- |
| `--image` | 待映射的查询图。使用与标定内参对应的已去畸变图像。本例为 `2560×1440` 的 `1789805870959.jpg`，也是脚本默认图像。 |
| `--pose` | 查询图的初始位姿 JSON，`pose.camera_to_ecef` 为 4×4 相机到 WGS84 地心坐标（ECEF）的矩阵。要求相机轴采用 OpenCV 约定，向右为 X、向下为 Y、向前为 Z，图像未镜像。若 JSON 包含 `image` 字段，其文件名必须与 `--image` 完全一致。省略时默认在图像路径后追加 `.json`，例如 `1789805870959.jpg.json`。 |
| `--mask` | 与查询图同宽同高且逐像素对应的掩码。转为灰度后，值大于 `0` 的像素参与映射，至少需要一个前景像素。省略时使用项目的 `masks/<图像主文件名>.png`。 |
| `--sparse` | 对应训练场景的 COLMAP 稀疏模型目录，包含 `cameras.bin`、`images.bin` 和 `points3D.bin`。默认是项目的 `sparse\0`，其中的 3D 点和相机位姿须与原始模型坐标系一致。 |
| `--reference-images` | COLMAP 的训练参考图目录。图像文件名和尺寸应与 `--sparse` 中的记录一致。本例使用 `images_2560x1440`，也是脚本默认路径。 |
| `--calibration` | 相机标定 JSON，包含 `K`（3×3 内参矩阵）、`image_width` 和 `image_height`。当标定尺寸与查询图尺寸不同时，脚本按横纵缩放比例换算焦距及主点。若位姿 JSON 有 `oriented_source_size`，标定尺寸须与查询图尺寸或该原图尺寸一致。 |
| `--references` | 每轮尝试选用的参考图数量上限，默认 `8`，最小 `2`。首轮按位置和朝向选择，未通过位姿验证时，同样用此数量上限按预计共视范围重选。 |
| `--model` | 用于渲染和映射的完整 2DGS PLY。可用配准前的原模型，或头部带 `comment georeference` 的 ENU 模型。默认是 `point_cloud\iteration_30000\point_cloud.ply`。 |
| `--georeference` | 第 1 步输出的 `georeference.json`，提供 `model_to_enu` 和 `enu_to_ecef`。它用于统一模型、COLMAP 和查询图初始位姿的坐标。若 PLY 已内嵌配准，同时传入的 JSON 须与内嵌变换一致。 |
| `--output-dir` | 保存位姿、掩码映射和叠加图的目录。单张模式默认是 `mask_mapping/<图像主文件名>`，批处理模式默认是 `mask_mapping/<清单主文件名>_batch`。 |

查询图内参也可用 `--intrinsics FX FY CX CY` 直接传入，依次是处理后图像的两个焦距和主点坐标，单位为像素。它与 `--calibration` 二选一。两者都省略时，脚本会优先读取样例图的预设标定，或读取位姿 JSON 中已标定的 `intrinsics.K`。

原始 PLY 省略 `--georeference` 时，脚本先在模型同级的 `wgs84` 和项目的 `output\wgs84` 查找配准 JSON，随后可用 `--gps-images` 指定的原始 JPEG 目录和 `--cameras` 指定的训练相机 JSON 重新拟合。这两个参数的默认值与第 1 步相同。

### 一次处理多张掩码

在项目根目录创建 `batch_mapping.json`。清单的每一项对应一张图像、它的位姿和一张掩码。相对路径以清单所在目录为基准，也可填写绝对路径。同一张图像有多个掩码时，为每张掩码写一项。

```json
[
  {
    "image": "images/1789805870959.jpg",
    "pose": "images/airPont_24PYIZ4wKO_0_1789805870959_12.0.json",
    "mask": "masks/1789805870959.png"
  },
  {
    "image": "images/1789806227731.jpg",
    "pose": "images/airPont_24PYIZ4wKO_23_1789806227731_11.90000057220459.json",
    "mask": "masks/1789806227731.png"
  }
]
```

用 `--batch` 指定清单，图像、位姿和掩码都从清单读取。整批使用命令指定的稀疏模型、参考图、标定、高斯模型和地理配准参数。

```powershell
& $gsPython -B '.\src\map_2dgs_mask.py' `
  --batch '.\batch_mapping.json' `
  --sparse '.\sparse\0' `
  --reference-images 'D:\Data\DjiData\拍摄带畸变参数\images_2560x1440' `
  --calibration 'D:\Data\DjiData\24PYIZ4wKO\calib_m4e.json' `
  --references 8 `
  --model $gsModel `
  --georeference "$gsRun\wgs84\georeference.json" `
  --output-dir "$gsRun\batch_mapping"
```

每项成功结果保存在带序号的子目录，如 `001_1789805870959` 和 `002_1789806227731`。批处理根目录中的 `batch_summary.json` 记录每项的状态、输出路径，以及成功项的有效像素数或失败原因。个别任务失败时，其余任务仍会继续，整批结束后返回退出码 `1`。

继续细分时，把第 3 步的 `--mapping-dir` 指向对应的成功子目录，并使用清单该项的 `--image` 和 `--mask`。

## 3. 局部细分并映射原图颜色

根据第 2 步的可见贡献选取前表面父高斯。沿各自的切平面生成子高斯并替换父高斯，给落在掩码内且贴近原可见表面的子高斯写入原图 RGB。

```powershell
& $gsPython -B '.\src\refine_2dgs_photo.py' `
  --image $gsImage `
  --mask $gsMask `
  --mapping-dir "$gsRun\mapping" `
  --sigma-px 0.65 `
  --coverage 0.85 `
  --output-dir "$gsRun\photo_split"
```

最终文件保存在 `$gsRun\photo_split`。

- `point_cloud_wgs84_enu_photo_split.ply`，细分并写入颜色后的完整 WGS84 ENU 高斯模型。
- `photo_split_preview.png`，原图、细分前后及 18° 斜视对比。

### 参数说明

| 参数 | 用途、范围和默认值 |
| --- | --- |
| `--image` | 提供颜色的查询图，使用与第 2 步相同的文件。默认是 `images\1789805870959.jpg`。 |
| `--mask` | 限定上色区域的掩码。尺寸和前景像素位置须与第 2 步存下的映射对应。默认是 `masks\1789805870959.png`。 |
| `--mapping-dir` | 第 2 步输出目录，需同时包含 `pose_refined.json` 和 `mask_mapping.npz`。脚本从位姿 JSON 读取源 PLY 的路径，运行时该文件须可读且保有映射时的顶点行序。省略此参数时，脚本使用项目的 `mask_mapping\output`。 |
| `--sigma-px` | 掩码支持区域内子高斯在查询视图中的目标投影标准差，单位为像素。默认 `0.65`，取有限正数。调小通常会让细分更密，增加子高斯数量及处理开销。 |
| `--coverage` | 决定选多少父高斯参与细分，取值为 `0 < coverage ≤ 1`，默认 `0.85`。程序先筛选与前表面深度接近、贡献足够的高斯，再按贡献排序，累加到这些合格贡献总权重的指定比例。增大此值通常会扩大参与细分的父高斯集合。 |
| `--output-dir` | 保存细分后模型和对比预览的目录。默认固定为项目的 `mask_mapping\photo_split_1789805870959`，处理其他图像时用该参数指定本次输出位置。 |

## 单独按相机包围盒裁剪模型

使用第 1 步生成的 ENU PLY 和训练用的 `cameras.json`。脚本将相机中心变换到 ENU，计算沿东、北、上三个轴的包围盒，再按高斯中心的位置筛选并保存新的 PLY。

```powershell
& $gsPython -B '.\src\crop_2dgs_by_camera_bounds.py' `
  --input "$gsRun\wgs84\point_cloud_wgs84_enu.ply" `
  --cameras '.\cameras.json' `
  --keep inside `
  --output "$gsRun\wgs84\point_cloud_camera_box_inside.ply"
```

### 参数说明

| 参数 | 用途、范围和默认值 |
| --- | --- |
| `--input` | 必填，已配准到 WGS84 局部 ENU 的 PLY。脚本从 PLY 头部的 `comment georeference` 读取坐标变换，第 1 步的完整模型包含该信息。 |
| `--cameras` | 与输入模型对应的训练相机 JSON，保存配准前的相机中心。脚本先将中心变换到 ENU，再按三个轴的最小值和最大值建盒。默认是项目根目录的 `cameras.json`。 |
| `--keep` | `inside`（默认）保留中心在盒内或盒边界上的高斯，`outside` 保留中心在盒外的高斯。判定时使用高斯中心的东、北、上坐标。 |
| `--output` | 必填，新的裁剪 PLY 文件路径。输出头部记录包围盒和裁剪数量信息。 |

