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
$gsMask = '.\masks\1789805870959.png'
```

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

## 2. 精调查询图位姿并映射掩码

用查询图的 JSON 位姿选取 8 张邻近训练图。通过 `sparse\0` 中的 COLMAP 观测建立 2D–3D 对应，用 PnP 和 RANSAC 精调位姿。脚本根据遮挡和可见贡献记录每个掩码像素对应的高斯 ID。

如果邻近参考图无法通过位姿验证，脚本会把已有 COLMAP 三维点投影到查询图的初始视野，按预测的共视覆盖重选参考图，然后重新匹配和验证。

```powershell
& $gsPython -B '.\src\map_2dgs_mask.py' `
  --image $gsImage `
  --pose '.\images\1789805870959.jpg.json' `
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
- `mask_mapping.npz`，掩码像素、表面深度、高斯 ID 和贡献权重。ID 对应原始完整 PLY 中从 0 开始的顶点行号。
- `alignment_overlay.png`，原图、2DGS 渲染和叠加对比。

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

## 单独按相机包围盒裁剪模型

使用第 1 步生成的 ENU PLY 和训练用的 `cameras.json`。脚本将相机中心变换到 ENU，计算沿东、北、上三个轴的包围盒，再按高斯中心的位置筛选并保存新的 PLY。

```powershell
& $gsPython -B '.\src\crop_2dgs_by_camera_bounds.py' `
  --input "$gsRun\wgs84\point_cloud_wgs84_enu.ply" `
  --cameras '.\cameras.json' `
  --keep inside `
  --output "$gsRun\wgs84\point_cloud_camera_box_inside.ply"
```

需要保留盒外的高斯时，使用 `--keep outside` 并为 `--output` 指定新的文件名。

